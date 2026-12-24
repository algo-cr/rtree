require "math"
require "./bbox"

class RTree(T)
  # Internal tree node storing contiguous BBox entries directly via raw pointers
  # (eliminating Array wrapper objects and unused child/value buffers).
  private class Node(T)
    property bbox : BBox
    getter? leaf : Bool
    property count : Int32
    getter cap : Int32
    getter bboxes : Pointer(BBox)
    getter values : Pointer(T)
    getter children : Pointer(Node(T))

    def initialize(@leaf : Bool, capacity : Int32 = 4)
      @bbox = BBox.new(0.0, 0.0, 0.0, 0.0)
      @count = 0
      @cap = capacity
      @bboxes = Pointer(BBox).malloc(capacity)
      if @leaf
        @values = Pointer(T).malloc(capacity)
        @children = Pointer(Node(T)).null
      else
        @values = Pointer(T).null
        @children = Pointer(Node(T)).malloc(capacity)
      end
    end

    def initialize(
      @leaf : Bool,
      @cap : Int32,
      @bboxes : Pointer(BBox),
      @values : Pointer(T),
      @children : Pointer(Node(T)),
    )
      @bbox = BBox.new(0.0, 0.0, 0.0, 0.0)
      @count = 0
    end

    @[AlwaysInline]
    def empty? : Bool
      @count == 0
    end

    @[AlwaysInline]
    def push_leaf(bb : BBox, value : T) : Nil
      i = @count
      @bboxes[i] = bb
      @values[i] = value
      @count = i + 1
    end

    @[AlwaysInline]
    def push_child(bb : BBox, child : Node(T)) : Nil
      i = @count
      @bboxes[i] = bb
      @children[i] = child
      @count = i + 1
    end

    @[AlwaysInline]
    def delete_leaf_at(i : Int32) : Nil
      last = @count - 1
      if i != last
        @bboxes[i] = @bboxes[last]
        @values[i] = @values[last]
      end
      (@values + last).clear(1)
      @count = last
    end

    @[AlwaysInline]
    def delete_child_at(i : Int32) : Nil
      last = @count - 1
      if i != last
        @bboxes[i] = @bboxes[last]
        @children[i] = @children[last]
      end
      (@children + last).clear(1)
      @count = last
    end

    def recompute_bbox : Nil
      n = @count
      return if n == 0
      ptr = @bboxes
      bb = ptr[0]
      b_min_x = bb.min_x
      b_min_y = bb.min_y
      b_max_x = bb.max_x
      b_max_y = bb.max_y
      i = 1
      while i < n
        cur = ptr[i]
        b_min_x = cur.min_x if cur.min_x < b_min_x
        b_min_y = cur.min_y if cur.min_y < b_min_y
        b_max_x = cur.max_x if cur.max_x > b_max_x
        b_max_y = cur.max_y if cur.max_y > b_max_y
        i += 1
      end
      @bbox = BBox.new(b_min_x, b_min_y, b_max_x, b_max_y)
    end
  end

  private struct SortItem
    property key : Float64
    property idx : Int32

    def initialize(@key : Float64, @idx : Int32)
    end
  end

  private struct KnnItem(T)
    getter dist_sq : Float64
    getter value : T

    def initialize(@dist_sq : Float64, @value : T)
    end
  end

  # Fixed-capacity binary max-heap tracking the top-k closest entries during
  # branch-and-bound k-NN search. Uses a stack-allocated buffer for k <= 32
  # to eliminate heap allocations during typical k-NN queries.
  private struct TopKHeap(T)
    getter k : Int32
    getter max_dist_sq : Float64
    getter size : Int32

    @inline_buf : StaticArray(KnnItem(T), 32)
    @heap_buf : Array(KnnItem(T))?

    def initialize(@k : Int32, initial_cap : Int32)
      @size = 0
      @max_dist_sq = Float64::INFINITY
      @inline_buf = uninitialized StaticArray(KnnItem(T), 32)
      @heap_buf = initial_cap > 32 ? Array(KnnItem(T)).new(initial_cap) : nil
    end

    @[AlwaysInline]
    def full? : Bool
      @size == @k
    end

    @[AlwaysInline]
    private def buf_ptr : Pointer(KnnItem(T))
      if hb = @heap_buf
        hb.to_unsafe
      else
        @inline_buf.to_unsafe
      end
    end

    @[AlwaysInline]
    def consider(dist_sq : Float64, value : T) : Nil
      if @size < @k
        if hb = @heap_buf
          hb << KnnItem(T).new(dist_sq, value)
          @size = hb.size
        else
          @inline_buf.to_unsafe[@size] = KnnItem(T).new(dist_sq, value)
          @size += 1
        end
        sift_up(@size - 1)
        if @size == @k
          @max_dist_sq = buf_ptr[0].dist_sq
        end
      elsif dist_sq < @max_dist_sq
        buf_ptr[0] = KnnItem(T).new(dist_sq, value)
        sift_down(0)
        @max_dist_sq = buf_ptr[0].dist_sq
      end
    end

    def into_sorted_results : Array({T, Float64})
      count = @size
      return [] of {T, Float64} if count == 0
      Array({T, Float64}).build(count) do |buf|
        idx = count - 1
        while idx >= 0
          top = pop_max
          buf[idx] = {top.value, Math.sqrt(top.dist_sq)}
          idx -= 1
        end
        count
      end
    end

    private def pop_max : KnnItem(T)
      ptr = buf_ptr
      top = ptr[0]
      @size -= 1
      if @size > 0
        ptr[0] = ptr[@size]
        sift_down(0)
      end
      top
    end

    @[AlwaysInline]
    private def sift_up(idx : Int32) : Nil
      ptr = buf_ptr
      item = ptr[idx]
      item_d = item.dist_sq
      while idx > 0
        parent = (idx - 1) >> 1
        p_item = ptr[parent]
        break if p_item.dist_sq >= item_d
        ptr[idx] = p_item
        idx = parent
      end
      ptr[idx] = item
    end

    @[AlwaysInline]
    private def sift_down(idx : Int32) : Nil
      n = @size
      ptr = buf_ptr
      item = ptr[idx]
      item_d = item.dist_sq
      loop do
        left = (idx << 1) + 1
        break if left >= n
        right = left + 1
        largest = left
        largest_d = ptr[left].dist_sq
        if right < n
          rd = ptr[right].dist_sq
          if rd > largest_d
            largest = right
            largest_d = rd
          end
        end
        break if item_d >= largest_d
        ptr[idx] = ptr[largest]
        idx = largest
      end
      ptr[idx] = item
    end
  end

  # Returns the total number of entries stored in this tree.
  getter size : Int32

  # Returns the maximum number of entries allowed per node before splitting.
  getter max_entries : Int32

  # Returns the minimum number of entries maintained per non-root node
  # (`Math.max(2, (max_entries * 2) // 5)`).
  getter min_entries : Int32

  @root : Node(T)
  @bulk_bbox_slab : Pointer(BBox)
  @bulk_val_slab : Pointer(T)
  @bulk_child_slab : Pointer(Node(T))

  # Creates an empty `RTree(T)` with the given node fanout `max_entries`
  # (default `16`).
  #
  # Raises `ArgumentError` if `max_entries < 4`.
  #
  # ```
  # require "rtree"
  #
  # tree = RTree(String).new(max_entries: 16)
  # tree.empty?      # => true
  # tree.max_entries # => 16
  # tree.min_entries # => 6
  # ```
  def initialize(@max_entries : Int32 = 16)
    raise ArgumentError.new("RTree max_entries must be >= 4, got #{@max_entries}") if @max_entries < 4
    @min_entries = Math.max(2, (@max_entries * 2) // 5)
    @size = 0
    @bulk_bbox_slab = Pointer(BBox).null
    @bulk_val_slab = Pointer(T).null
    @bulk_child_slab = Pointer(Node(T)).null
    @root = Node(T).new(leaf: true, capacity: @max_entries + 1)
  end

  # Returns `true` if this tree contains no entries.
  #
  # ```
  # tree = RTree(Int32).new
  # tree.empty? # => true
  # tree.insert(RTree::BBox.from_point(0.0, 0.0), 1)
  # tree.empty? # => false
  # ```
  def empty? : Bool
    @size == 0
  end

  # Returns the minimum bounding box enclosing all entries in this tree, or
  # `RTree::BBox.empty` if the tree is empty.
  #
  # ```
  # tree = RTree(Int32).new
  # tree.bounds.empty? # => true
  #
  # tree.insert(RTree::BBox.new(0.0, 0.0, 2.0, 3.0), 1)
  # tree.insert(RTree::BBox.new(4.0, 1.0, 6.0, 5.0), 2)
  # tree.bounds # => RTree::BBox(@min_x=0.0, @min_y=0.0, @max_x=6.0, @max_y=5.0)
  # ```
  def bounds : BBox
    @size == 0 ? BBox.empty : @root.bbox
  end

  # Removes all entries from this tree and resets it to an empty state.
  #
  # ```
  # tree = RTree(Int32).new
  # tree.insert(RTree::BBox.from_point(1.0, 2.0), 42)
  # tree.clear
  # tree.empty? # => true
  # ```
  def clear : Nil
    @size = 0
    @bulk_bbox_slab = Pointer(BBox).null
    @bulk_val_slab = Pointer(T).null
    @bulk_child_slab = Pointer(Node(T)).null
    @root = Node(T).new(leaf: true, capacity: @max_entries + 1)
  end

  # Iterates over every `{bbox, value}` entry stored in this tree in tree
  # traversal order.
  #
  # ```
  # tree = RTree(String).new
  # tree.insert(RTree::BBox.from_point(1.0, 2.0), "a")
  # tree.insert(RTree::BBox.from_point(3.0, 4.0), "b")
  #
  # values = [] of String
  # tree.each { |_bbox, value| values << value }
  # values.sort # => ["a", "b"]
  # ```
  def each(&block : BBox, T ->) : Nil
    return if @size == 0
    each_node(@root, &block)
  end

  private def each_node(node : Node(T), &block : BBox, T ->) : Nil
    n = node.count
    if node.leaf?
      bptr = node.bboxes
      vptr = node.values
      i = 0
      while i < n
        yield bptr[i], vptr[i]
        i += 1
      end
    else
      cptr = node.children
      i = 0
      while i < n
        each_node(cptr[i], &block)
        i += 1
      end
    end
  end

  # :nodoc:
  protected def self.validate_bbox!(bbox : BBox) : Nil
    if bbox.min_x.nan? || bbox.min_y.nan? || bbox.max_x.nan? || bbox.max_y.nan? ||
       bbox.min_x > bbox.max_x || bbox.min_y > bbox.max_y
      raise ArgumentError.new("RTree requires a non-empty BBox without NaN coordinates")
    end
  end

  # Partitions `ptr[left..right]` so that every multiple of `step` in
  # `(left..right]` cleanly separates smaller keys on the left from larger keys
  # on the right in O(N log(N / step)) time using Floyd-Rivest selection.
  private def self.multi_select(ptr : Pointer(SortItem), left : Int32, right : Int32, step : Int32) : Nil
    return if right - left < step
    buckets = (right - left) // step + 1
    return if buckets <= 1
    mid = left + (buckets >> 1) * step
    quickselect(ptr, left, right, mid)
    multi_select(ptr, left, mid - 1, step) if mid - 1 - left >= step
    multi_select(ptr, mid, right, step) if right - mid >= step
  end

  private def self.quickselect(ptr : Pointer(SortItem), left : Int32, right : Int32, k : Int32) : Nil
    while right > left
      if right - left > 600
        n = (right - left + 1).to_f64
        i_f = (k - left + 1).to_f64
        z = Math.log(n)
        s = 0.5 * Math.exp(2.0 * z / 3.0)
        sd = 0.5 * Math.sqrt(z * s * (n - s) / n) * (i_f - n * 0.5 < 0.0 ? -1.0 : 1.0)
        new_left = Math.max(left, (k.to_f64 - i_f * s / n + sd).floor.to_i32)
        new_right = Math.min(right, (k.to_f64 + (n - i_f) * s / n + sd).floor.to_i32)
        quickselect(ptr, new_left, new_right, k)
      end

      t = ptr[k].key
      i = left
      j = right

      tmp = ptr[left]
      ptr[left] = ptr[k]
      ptr[k] = tmp
      if ptr[right].key > t
        tmp = ptr[left]
        ptr[left] = ptr[right]
        ptr[right] = tmp
      end

      while i < j
        tmp = ptr[i]
        ptr[i] = ptr[j]
        ptr[j] = tmp
        i += 1
        j -= 1
        while ptr[i].key < t
          i += 1
        end
        while ptr[j].key > t
          j -= 1
        end
      end

      if ptr[left].key == t
        tmp = ptr[left]
        ptr[left] = ptr[j]
        ptr[j] = tmp
      else
        j += 1
        tmp = ptr[j]
        ptr[j] = ptr[right]
        ptr[right] = tmp
      end

      if j <= k
        left = j + 1
      end
      if k <= j
        right = j - 1
      end
    end
  end

  # Constructs a tightly packed, minimal-overlap `RTree(T)` from `entries` in
  # O(N log N) time using the Sort-Tile-Recursive (STR) bulk-loading algorithm
  # with multi-way Floyd-Rivest selection and contiguous slab allocation.
  #
  # Raises `ArgumentError` if `max_entries < 4` or if any entry has an empty
  # bounding box or `NaN` coordinates.
  #
  # ```
  # require "rtree"
  #
  # entries = [
  #   {RTree::BBox.new(0.0, 0.0, 1.0, 1.0), "a"},
  #   {RTree::BBox.new(2.0, 2.0, 3.0, 3.0), "b"},
  # ]
  # tree = RTree(String).bulk_load(entries, max_entries: 16)
  # tree.size                  # => 2
  # tree.query_point(0.5, 0.5) # => ["a"]
  # ```
  def self.bulk_load(entries : Array({BBox, T}), max_entries : Int32 = 16) : RTree(T)
    tree = new(max_entries: max_entries)
    return tree if entries.empty?

    m = tree.max_entries
    cap = m + 1
    n = entries.size
    eptr = entries.to_unsafe

    x_items = Pointer(SortItem).malloc(n)
    i = 0
    while i < n
      bb = eptr[i][0]
      if bb.min_x.nan? || bb.min_y.nan? || bb.max_x.nan? || bb.max_y.nan? ||
         bb.min_x > bb.max_x || bb.min_y > bb.max_y
        raise ArgumentError.new("RTree requires a non-empty BBox without NaN coordinates")
      end
      x_items[i] = SortItem.new(bb.min_x + bb.max_x, i)
      i += 1
    end

    leaf_count = (n + m - 1) // m
    # Compute exact total internal node count across all levels upward for slab allocation
    internal_count = 0
    lvl = leaf_count
    while lvl > 1
      lvl = (lvl + m - 1) // m
      internal_count += lvl
    end
    total_nodes = leaf_count + internal_count

    bbox_slab = Pointer(BBox).malloc(total_nodes * cap)
    val_slab = Pointer(T).malloc(leaf_count * cap)
    child_slab = internal_count > 0 ? Pointer(Node(T)).malloc(internal_count * cap) : Pointer(Node(T)).null
    bbox_off = 0
    val_off = 0
    child_off = 0
    null_children = Pointer(Node(T)).null
    null_vals = Pointer(T).null

    slices = Math.max(1, Math.sqrt(leaf_count.to_f64).ceil.to_i32)
    slice_cap = slices * m

    multi_select(x_items, 0, n - 1, slice_cap) if n > slice_cap

    y_items = Pointer(SortItem).malloc(Math.min(slice_cap, n))
    nodes = Array(Node(T)).new(leaf_count)

    pos = 0
    while pos < n
      slice_end = pos + slice_cap
      slice_end = n if slice_end > n
      slice_len = slice_end - pos

      j = 0
      while j < slice_len
        orig_idx = x_items[pos + j].idx
        bb = eptr[orig_idx][0]
        y_items[j] = SortItem.new(bb.min_y + bb.max_y, orig_idx)
        j += 1
      end

      multi_select(y_items, 0, slice_len - 1, m) if slice_len > m

      k = 0
      while k < slice_len
        g_end = k + m
        g_end = slice_len if g_end > slice_len
        lbboxes = bbox_slab + bbox_off
        lvals = val_slab + val_off
        bbox_off += cap
        val_off += cap
        leaf = Node(T).new(true, cap, lbboxes, lvals, null_children)

        first_entry = eptr[y_items[k].idx]
        bb0 = first_entry[0]
        b_min_x = bb0.min_x
        b_min_y = bb0.min_y
        b_max_x = bb0.max_x
        b_max_y = bb0.max_y
        lbboxes[0] = bb0
        lvals[0] = first_entry[1]

        out_i = 1
        j2 = k + 1
        while j2 < g_end
          entry = eptr[y_items[j2].idx]
          bb = entry[0]
          lbboxes[out_i] = bb
          lvals[out_i] = entry[1]
          b_min_x = bb.min_x if bb.min_x < b_min_x
          b_min_y = bb.min_y if bb.min_y < b_min_y
          b_max_x = bb.max_x if bb.max_x > b_max_x
          b_max_y = bb.max_y if bb.max_y > b_max_y
          out_i += 1
          j2 += 1
        end
        leaf.count = out_i
        leaf.bbox = BBox.new(b_min_x, b_min_y, b_max_x, b_max_y)
        nodes << leaf
        k = g_end
      end
      pos = slice_end
    end

    while nodes.size > 1
      nn = nodes.size
      parent_count = (nn + m - 1) // m
      pslices = Math.max(1, Math.sqrt(parent_count.to_f64).ceil.to_i32)
      pslice_cap = pslices * m

      nptr = nodes.to_unsafe
      i = 0
      while i < nn
        bb = nptr[i].bbox
        x_items[i] = SortItem.new(bb.min_x + bb.max_x, i)
        i += 1
      end
      multi_select(x_items, 0, nn - 1, pslice_cap) if nn > pslice_cap

      parents = Array(Node(T)).new(parent_count)
      p_pos = 0
      while p_pos < nn
        p_end = p_pos + pslice_cap
        p_end = nn if p_end > nn
        p_len = p_end - p_pos

        j = 0
        while j < p_len
          ni = x_items[p_pos + j].idx
          bb = nptr[ni].bbox
          y_items[j] = SortItem.new(bb.min_y + bb.max_y, ni)
          j += 1
        end
        multi_select(y_items, 0, p_len - 1, m) if p_len > m

        k = 0
        while k < p_len
          g_end = k + m
          g_end = p_len if g_end > p_len
          pbboxes = bbox_slab + bbox_off
          pchildren = child_slab + child_off
          bbox_off += cap
          child_off += cap
          parent = Node(T).new(false, cap, pbboxes, null_vals, pchildren)

          c0 = nptr[y_items[k].idx]
          bb0 = c0.bbox
          b_min_x = bb0.min_x
          b_min_y = bb0.min_y
          b_max_x = bb0.max_x
          b_max_y = bb0.max_y
          pbboxes[0] = bb0
          pchildren[0] = c0

          out_i = 1
          j2 = k + 1
          while j2 < g_end
            child = nptr[y_items[j2].idx]
            bb = child.bbox
            pbboxes[out_i] = bb
            pchildren[out_i] = child
            b_min_x = bb.min_x if bb.min_x < b_min_x
            b_min_y = bb.min_y if bb.min_y < b_min_y
            b_max_x = bb.max_x if bb.max_x > b_max_x
            b_max_y = bb.max_y if bb.max_y > b_max_y
            out_i += 1
            j2 += 1
          end
          parent.count = out_i
          parent.bbox = BBox.new(b_min_x, b_min_y, b_max_x, b_max_y)
          parents << parent
          k = g_end
        end
        p_pos = p_end
      end
      nodes = parents
    end

    tree.set_bulk_root(nodes[0], n, bbox_slab, val_slab, child_slab)
    tree
  end

  # :nodoc:
  protected def set_bulk_root(
    root : Node(T),
    count : Int32,
    bbox_slab : Pointer(BBox),
    val_slab : Pointer(T),
    child_slab : Pointer(Node(T)),
  ) : Nil
    @root = root
    @size = count
    @bulk_bbox_slab = bbox_slab
    @bulk_val_slab = val_slab
    @bulk_child_slab = child_slab
  end

  # Dynamically inserts `value` indexed by `bbox` using R\*-Tree overlap-
  # enlargement child selection and topological minimum-margin axis splits.
  #
  # Duplicate `{bbox, value}` pairs are allowed and stored independently.
  # Raises `ArgumentError` if `bbox` is empty or contains `NaN` coordinates.
  #
  # ```
  # tree = RTree(String).new
  # tree.insert(RTree::BBox.new(0.0, 0.0, 10.0, 10.0), "park")
  # tree.size # => 1
  # ```
  def insert(bbox : BBox, value : T) : Nil
    self.class.validate_bbox!(bbox)
    split_node = insert_recursive(@root, bbox, value)
    @size += 1
    if split_node
      new_root = Node(T).new(leaf: false, capacity: @max_entries + 1)
      new_root.push_child(@root.bbox, @root)
      new_root.push_child(split_node.bbox, split_node)
      new_root.bbox = @root.bbox.expand_unchecked(split_node.bbox)
      @root = new_root
    end
  end

  # Removes one entry matching both `bbox` and `value`.
  #
  # Returns `true` if a matching entry was found and removed, or `false`
  # otherwise. Underflowing nodes are condensed and their remaining leaf
  # entries are reinserted via the CondenseTree algorithm to preserve tree
  # balance.
  #
  # ```
  # tree = RTree(String).new
  # box = RTree::BBox.from_point(5.0, 5.0)
  # tree.insert(box, "fountain")
  #
  # tree.delete(box, "fountain") # => true
  # tree.delete(box, "fountain") # => false
  # ```
  def delete(bbox : BBox, value : T) : Bool
    return false if @size == 0 || !@root.bbox.intersects?(bbox)
    orphans = [] of {BBox, T}
    found = delete_recursive(@root, bbox, value, orphans)
    return false unless found

    @size -= 1
    if @size == 0
      @root = Node(T).new(leaf: true, capacity: @max_entries + 1)
      return true
    end

    while !@root.leaf? && @root.count == 1
      @root = @root.children[0]
    end

    unless orphans.empty?
      @size -= orphans.size
      orphans.each do |obb, oval|
        insert(obb, oval)
      end
    end

    true
  end

  private def delete_recursive(
    node : Node(T),
    bbox : BBox,
    value : T,
    orphans : Array({BBox, T}),
  ) : Bool
    n = node.count
    bptr = node.bboxes

    if node.leaf?
      vptr = node.values
      i = 0
      while i < n
        if bptr[i] == bbox && vptr[i] == value
          node.delete_leaf_at(i)
          node.recompute_bbox unless node.empty?
          return true
        end
        i += 1
      end
      return false
    end

    cptr = node.children
    bx0 = bbox.min_x; by0 = bbox.min_y; bx1 = bbox.max_x; by1 = bbox.max_y
    i = 0
    while i < n
      bb = bptr[i]
      if bb.max_x >= bx0 && bb.min_x <= bx1 && bb.max_y >= by0 && bb.min_y <= by1
        child = cptr[i]
        if delete_recursive(child, bbox, value, orphans)
          if child.count < @min_entries
            node.delete_child_at(i)
            collect_leaf_entries(child, orphans)
          else
            bptr[i] = child.bbox
          end
          node.recompute_bbox unless node.empty?
          return true
        end
      end
      i += 1
    end
    false
  end

  private def collect_leaf_entries(node : Node(T), acc : Array({BBox, T})) : Nil
    n = node.count
    if node.leaf?
      bptr = node.bboxes
      vptr = node.values
      i = 0
      while i < n
        acc << {bptr[i], vptr[i]}
        i += 1
      end
    else
      cptr = node.children
      i = 0
      while i < n
        collect_leaf_entries(cptr[i], acc)
        i += 1
      end
    end
  end

  # Returns all values whose bounding boxes intersect or touch `bbox`.
  #
  # Returns an empty array if the tree is empty or `bbox` is empty (including
  # boxes with `NaN` coordinates). Safe to call concurrently from multiple
  # fibers/threads while no writes are occurring.
  #
  # ```
  # tree = RTree(String).new
  # tree.insert(RTree::BBox.new(0.0, 0.0, 10.0, 10.0), "park")
  # tree.insert(RTree::BBox.new(20.0, 20.0, 30.0, 30.0), "museum")
  #
  # tree.query(RTree::BBox.new(5.0, 5.0, 15.0, 15.0)) # => ["park"]
  # ```
  def query(bbox : BBox) : Array(T)
    return [] of T if @size == 0 || bbox.empty?
    q_min_x = bbox.min_x
    q_min_y = bbox.min_y
    q_max_x = bbox.max_x
    q_max_y = bbox.max_y
    rb = @root.bbox
    return [] of T if rb.max_x < q_min_x || rb.min_x > q_max_x || rb.max_y < q_min_y || rb.min_y > q_max_y

    query_iterative(q_min_x, q_min_y, q_max_x, q_max_y)
  end

  # Returns all values whose bounding boxes contain the point `(x, y)`
  # (including boundary edges and corners).
  #
  # Returns an empty array if the tree is empty or if `x` or `y` is `NaN`.
  # Safe to call concurrently from multiple fibers/threads while no writes are
  # occurring.
  #
  # ```
  # tree = RTree(String).new
  # tree.insert(RTree::BBox.new(0.0, 0.0, 10.0, 10.0), "park")
  # tree.insert(RTree::BBox.from_point(5.0, 5.0), "fountain")
  #
  # tree.query_point(5.0, 5.0).sort # => ["fountain", "park"]
  # ```
  def query_point(x : Float64, y : Float64) : Array(T)
    return [] of T if @size == 0 || x.nan? || y.nan?
    rb = @root.bbox
    return [] of T if x < rb.min_x || x > rb.max_x || y < rb.min_y || y > rb.max_y

    query_iterative(x, y, x, y)
  end

  # Computes a bitmask (bit i = 1 iff bboxes[i] intersects query box) for n <= 64
  # with zero branches per entry using NEON on aarch64.
  @[AlwaysInline]
  private def bbox_intersect_mask(
    bptr : Pointer(BBox),
    n : Int32,
    q_min_x : Float64,
    q_min_y : Float64,
    q_max_x : Float64,
    q_max_y : Float64,
  ) : UInt64
    {% if flag?(:aarch64) %}
      mask = 0_u64
      bit = 1_u64
      count = n.to_u64
      asm(
        "fmov d0, ${1:d}\n" \
        "fmov d1, ${2:d}\n" \
        "ins v0.d[1], v1.d[0]\n" \
        "fmov d2, ${3:d}\n" \
        "fmov d3, ${4:d}\n" \
        "ins v2.d[1], v3.d[0]\n" \
        "mov x9, $5\n" \
        "mov x10, $6\n" \
        "mov x11, #0\n" \
        "mov x12, #1\n" \
        "cbz x10, 2f\n" \
        "1:\n" \
        "ldp q4, q5, [x9], #32\n" \
        "fcmge v4.2d, v2.2d, v4.2d\n" \
        "fcmge v5.2d, v5.2d, v0.2d\n" \
        "and v4.16b, v4.16b, v5.16b\n" \
        "umov x13, v4.d[0]\n" \
        "umov x14, v4.d[1]\n" \
        "and x13, x13, x14\n" \
        "and x13, x13, x12\n" \
        "orr x11, x11, x13\n" \
        "lsl x12, x12, #1\n" \
        "subs x10, x10, #1\n" \
        "b.ne 1b\n" \
        "2:\n" \
        "mov $0, x11\n"
              : "=&r"(mask)
              : "w"(q_min_x), "w"(q_min_y), "w"(q_max_x), "w"(q_max_y), "r"(bptr), "r"(count)
              : "x9", "x10", "x11", "x12", "x13", "x14",
                "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory"
      )
      mask
    {% else %}
      mask = 0_u64
      i = 0
      while i < n
        bb = bptr[i]
        if (bb.max_x >= q_min_x) & (bb.min_x <= q_max_x) &
             (bb.max_y >= q_min_y) & (bb.min_y <= q_max_y)
          mask |= (1_u64 << i)
        end
        i += 1
      end
      mask
    {% end %}
  end

  # Computes squared Euclidean distance from (x, y) to each bbox in bptr[0...n]
  # into out_dists[0...n] using branchless NEON SIMD on aarch64.
  @[AlwaysInline]
  private def batch_min_dist_sq(
    bptr : Pointer(BBox),
    n : Int32,
    x : Float64,
    y : Float64,
    out_dists : Pointer(Float64),
  ) : Nil
    {% if flag?(:aarch64) %}
      count = n.to_u64
      asm(
        "fmov d0, ${0:d}\n" \
        "fmov d1, ${1:d}\n" \
        "ins v0.d[1], v1.d[0]\n" \
        "movi v1.2d, #0\n" \
        "mov x9, $2\n" \
        "mov x10, $3\n" \
        "mov x11, $4\n" \
        "cbz x11, 2f\n" \
        "1:\n" \
        "ldp q2, q3, [x9], #32\n" \
        "fsub v2.2d, v2.2d, v0.2d\n" \
        "fsub v3.2d, v0.2d, v3.2d\n" \
        "fmaxnm v2.2d, v2.2d, v3.2d\n" \
        "fmaxnm v2.2d, v2.2d, v1.2d\n" \
        "fmul v2.2d, v2.2d, v2.2d\n" \
        "faddp d2, v2.2d\n" \
        "str d2, [x10], #8\n" \
        "subs x11, x11, #1\n" \
        "b.ne 1b\n" \
        "2:\n"
              :
: "w"(x), "w"(y), "r"(bptr), "r"(out_dists), "r"(count)
              : "x9", "x10", "x11", "v0", "v1", "v2", "v3", "cc", "memory"
      )
    {% else %}
      i = 0
      while i < n
        out_dists[i] = bptr[i].min_dist_sq_unchecked(x, y)
        i += 1
      end
    {% end %}
  end

  private def query_iterative(
    q_min_x : Float64,
    q_min_y : Float64,
    q_max_x : Float64,
    q_max_y : Float64,
  ) : Array(T)
    stack = uninitialized StaticArray(Node(T), 64)
    sptr = stack.to_unsafe
    sptr[0] = @root
    sp = 1
    overflow : Array(Node(T))? = nil

    inline_res = uninitialized StaticArray(T, 64)
    rptr = inline_res.to_unsafe
    rcount = 0
    heap_res : Array(T)? = nil

    loop do
      node = if sp > 0
               sp -= 1
               sptr[sp]
             elsif (ov = overflow) && !ov.empty?
               ov.pop
             else
               break
             end

      n = node.count
      bptr = node.bboxes

      if n <= 64
        mask = bbox_intersect_mask(bptr, n, q_min_x, q_min_y, q_max_x, q_max_y)
        next if mask == 0_u64

        if node.leaf?
          vptr = node.values
          if hr = heap_res
            while mask != 0_u64
              idx = mask.trailing_zeros_count.to_i32
              mask &= mask &- 1_u64
              hr << vptr[idx]
            end
          else
            while mask != 0_u64
              idx = mask.trailing_zeros_count.to_i32
              mask &= mask &- 1_u64
              if rcount < 64
                rptr[rcount] = vptr[idx]
                rcount += 1
              else
                hr2 = Array(T).new(128)
                k = 0
                while k < 64
                  hr2 << rptr[k]
                  k += 1
                end
                hr2 << vptr[idx]
                heap_res = hr2
                while mask != 0_u64
                  idx2 = mask.trailing_zeros_count.to_i32
                  mask &= mask &- 1_u64
                  hr2 << vptr[idx2]
                end
                break
              end
            end
          end
        else
          cptr = node.children
          while mask != 0_u64
            idx = mask.trailing_zeros_count.to_i32
            mask &= mask &- 1_u64
            if sp < 64
              sptr[sp] = cptr[idx]
              sp += 1
            else
              ov = overflow || (overflow = Array(Node(T)).new(32))
              ov << cptr[idx]
            end
          end
        end
      else
        if node.leaf?
          vptr = node.values
          hr = heap_res
          i = 0
          while i < n
            bb = bptr[i]
            if (bb.max_x >= q_min_x) & (bb.min_x <= q_max_x) &
                 (bb.max_y >= q_min_y) & (bb.min_y <= q_max_y)
              if hr
                hr << vptr[i]
              elsif rcount < 64
                rptr[rcount] = vptr[i]
                rcount += 1
              else
                hr = Array(T).new(128)
                k = 0
                while k < 64
                  hr << rptr[k]
                  k += 1
                end
                hr << vptr[i]
                heap_res = hr
              end
            end
            i += 1
          end
        else
          cptr = node.children
          i = 0
          while i < n
            bb = bptr[i]
            if (bb.max_x >= q_min_x) & (bb.min_x <= q_max_x) &
                 (bb.max_y >= q_min_y) & (bb.min_y <= q_max_y)
              if sp < 64
                sptr[sp] = cptr[i]
                sp += 1
              else
                ov = overflow || (overflow = Array(Node(T)).new(32))
                ov << cptr[i]
              end
            end
            i += 1
          end
        end
      end
    end

    if hr = heap_res
      hr
    elsif rcount == 0
      [] of T
    else
      Array(T).build(rcount) do |buf|
        buf.copy_from(rptr, rcount)
        rcount
      end
    end
  end

  # Returns up to `k` nearest `{value, distance}` pairs ordered by ascending
  # Euclidean distance from `(x, y)` to each entry's bounding box.
  #
  # Entries whose bounding box contains `(x, y)` have distance `0.0`. Returns
  # an empty array if `k <= 0`, the tree is empty, or `x`/`y` is `NaN`. Uses an
  # inline stack-allocated max-heap for `k <= 32` and is safe to call
  # concurrently from multiple fibers/threads while no writes are occurring.
  #
  # ```
  # tree = RTree(String).new
  # tree.insert(RTree::BBox.new(0.0, 0.0, 10.0, 10.0), "park")
  # tree.insert(RTree::BBox.new(20.0, 20.0, 30.0, 30.0), "museum")
  #
  # tree.nearest(22.0, 22.0, 1) # => [{"museum", 0.0}]
  # ```
  def nearest(x : Float64, y : Float64, k : Int32) : Array({T, Float64})
    return [] of {T, Float64} if k <= 0 || @size == 0 || x.nan? || y.nan?
    cap = k < @size ? k : @size
    heap = TopKHeap(T).new(k, cap)
    nearest_dfs(@root, x, y, pointerof(heap))
    heap.into_sorted_results
  end

  # Computes squared Euclidean distance from (x, y) to each bbox in bptr[0...n]
  # into out_dists[0...n] and returns a bitmask of indices with d2 < limit.
  @[AlwaysInline]
  private def batch_min_dist_sq_mask(
    bptr : Pointer(BBox),
    n : Int32,
    x : Float64,
    y : Float64,
    limit : Float64,
    out_dists : Pointer(Float64),
  ) : UInt64
    {% if flag?(:aarch64) %}
      mask = 0_u64
      count = n.to_u64
      asm(
        "fmov d0, ${1:d}\n" \
        "fmov d1, ${2:d}\n" \
        "ins v0.d[1], v1.d[0]\n" \
        "movi v1.2d, #0\n" \
        "fmov d5, ${3:d}\n" \
        "mov x9, $4\n" \
        "mov x10, $5\n" \
        "mov x11, $6\n" \
        "mov x12, #0\n" \
        "mov x13, #1\n" \
        "cbz x11, 2f\n" \
        "1:\n" \
        "ldp q2, q3, [x9], #32\n" \
        "fsub v2.2d, v2.2d, v0.2d\n" \
        "fsub v3.2d, v0.2d, v3.2d\n" \
        "fmaxnm v2.2d, v2.2d, v3.2d\n" \
        "fmaxnm v2.2d, v2.2d, v1.2d\n" \
        "fmul v2.2d, v2.2d, v2.2d\n" \
        "faddp d2, v2.2d\n" \
        "str d2, [x10], #8\n" \
        "fcmgt d4, d5, d2\n" \
        "fmov x14, d4\n" \
        "and x14, x14, x13\n" \
        "orr x12, x12, x14\n" \
        "lsl x13, x13, #1\n" \
        "subs x11, x11, #1\n" \
        "b.ne 1b\n" \
        "2:\n" \
        "mov $0, x12\n"
              : "=&r"(mask)
              : "w"(x), "w"(y), "w"(limit), "r"(bptr), "r"(out_dists), "r"(count)
              : "x9", "x10", "x11", "x12", "x13", "x14",
                "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory"
      )
      mask
    {% else %}
      mask = 0_u64
      i = 0
      while i < n
        d2 = bptr[i].min_dist_sq_unchecked(x, y)
        out_dists[i] = d2
        mask |= (1_u64 << i) if d2 < limit
        i += 1
      end
      mask
    {% end %}
  end

  private def nearest_leaf(node : Node(T), x : Float64, y : Float64, heap_ptr : Pointer(TopKHeap(T))) : Nil
    n = node.count
    bptr = node.bboxes
    vptr = node.values
    if n <= 32
      raw_d = uninitialized StaticArray(Float64, 32)
      rdptr = raw_d.to_unsafe
      if heap_ptr.value.full?
        limit = heap_ptr.value.max_dist_sq
        mask = batch_min_dist_sq_mask(bptr, n, x, y, limit, rdptr)
        return if mask == 0_u64
        while mask != 0_u64
          idx = mask.trailing_zeros_count.to_i32
          mask &= mask &- 1_u64
          d2 = rdptr[idx]
          if d2 < limit
            heap_ptr.value.consider(d2, vptr[idx])
            limit = heap_ptr.value.max_dist_sq
          end
        end
      else
        batch_min_dist_sq(bptr, n, x, y, rdptr)
        limit = heap_ptr.value.max_dist_sq
        i = 0
        while i < n
          d2 = rdptr[i]
          if d2 < limit || !heap_ptr.value.full?
            heap_ptr.value.consider(d2, vptr[i])
            limit = heap_ptr.value.max_dist_sq
          end
          i += 1
        end
      end
    else
      limit = heap_ptr.value.max_dist_sq
      full = heap_ptr.value.full?
      i = 0
      while i < n
        d2 = bptr[i].min_dist_sq_unchecked(x, y)
        if d2 < limit || !full
          heap_ptr.value.consider(d2, vptr[i])
          limit = heap_ptr.value.max_dist_sq
          full = heap_ptr.value.full?
        end
        i += 1
      end
    end
  end

  private def nearest_dfs(node : Node(T), x : Float64, y : Float64, heap_ptr : Pointer(TopKHeap(T))) : Nil
    if node.leaf?
      nearest_leaf(node, x, y, heap_ptr)
      return
    end

    n = node.count
    bptr = node.bboxes
    cptr = node.children
    if n <= 32
      int_d = uninitialized StaticArray(Float64, 32)
      idptr = int_d.to_unsafe
      dists = uninitialized StaticArray(Float64, 32)
      idxs = uninitialized StaticArray(Int32, 32)
      dptr = dists.to_unsafe
      iptr = idxs.to_unsafe
      count = 0

      if heap_ptr.value.full?
        limit = heap_ptr.value.max_dist_sq
        mask = batch_min_dist_sq_mask(bptr, n, x, y, limit, idptr)
        return if mask == 0_u64
        while mask != 0_u64
          i = mask.trailing_zeros_count.to_i32
          mask &= mask &- 1_u64
          d2 = idptr[i]
          pos = count
          while pos > 0 && dptr[pos - 1] > d2
            dptr[pos] = dptr[pos - 1]
            iptr[pos] = iptr[pos - 1]
            pos -= 1
          end
          dptr[pos] = d2
          iptr[pos] = i
          count += 1
        end
      else
        batch_min_dist_sq(bptr, n, x, y, idptr)
        i = 0
        while i < n
          d2 = idptr[i]
          pos = count
          while pos > 0 && dptr[pos - 1] > d2
            dptr[pos] = dptr[pos - 1]
            iptr[pos] = iptr[pos - 1]
            pos -= 1
          end
          dptr[pos] = d2
          iptr[pos] = i
          count += 1
          i += 1
        end
      end

      j = 0
      while j < count
        d2 = dptr[j]
        break if heap_ptr.value.full? && d2 >= heap_ptr.value.max_dist_sq
        child = cptr[iptr[j]]
        if child.leaf?
          nearest_leaf(child, x, y, heap_ptr)
        else
          nearest_dfs(child, x, y, heap_ptr)
        end
        j += 1
      end
    else
      cands = Array({Float64, Int32}).new(n)
      limit = heap_ptr.value.max_dist_sq
      full = heap_ptr.value.full?
      i = 0
      while i < n
        d2 = bptr[i].min_dist_sq_unchecked(x, y)
        cands << {d2, i} if !full || d2 < limit
        i += 1
      end
      cands.sort_by!(&.[0])
      cands.each do |d2, ci|
        break if heap_ptr.value.full? && d2 >= heap_ptr.value.max_dist_sq
        nearest_dfs(cptr[ci], x, y, heap_ptr)
      end
    end
  end

  private def insert_recursive(node : Node(T), bbox : BBox, value : T) : Node(T)?
    if node.leaf?
      node.bbox = node.empty? ? bbox : node.bbox.expand_unchecked(bbox)
      node.push_leaf(bbox, value)
      if node.count > @max_entries
        return split_leaf(node)
      end
      nil
    else
      child_idx = choose_child_index(node, bbox)
      child = node.children[child_idx]
      split_child = insert_recursive(child, bbox, value)
      node.bboxes[child_idx] = child.bbox
      if split_child
        node.push_child(split_child.bbox, split_child)
        if node.count > @max_entries
          return split_internal(node)
        else
          node.recompute_bbox
        end
      else
        node.bbox = node.bbox.expand_unchecked(bbox)
      end
      nil
    end
  end

  private def choose_child_index(node : Node(T), bbox : BBox) : Int32
    n = node.count
    bptr = node.bboxes
    qx0 = bbox.min_x
    qy0 = bbox.min_y
    qx1 = bbox.max_x
    qy1 = bbox.max_y

    if node.children[0].leaf? && n <= 32
      best_idx = 0
      best_ovl_enl = Float64::INFINITY
      best_area_enl = Float64::INFINITY
      best_area = Float64::INFINITY

      i = 0
      while i < n
        bb = bptr[i]
        bx0 = bb.min_x; by0 = bb.min_y; bx1 = bb.max_x; by1 = bb.max_y
        area_before = (bx1 - bx0) * (by1 - by0)

        if qx0 >= bx0 && qx1 <= bx1 && qy0 >= by0 && qy1 <= by1
          if 0.0 < best_ovl_enl ||
             (0.0 == best_ovl_enl && (0.0 < best_area_enl ||
             (0.0 == best_area_enl && area_before < best_area)))
            best_idx = i
            best_ovl_enl = 0.0
            best_area_enl = 0.0
            best_area = area_before
          end
          i += 1
          next
        end

        ex0 = bx0 < qx0 ? bx0 : qx0
        ey0 = by0 < qy0 ? by0 : qy0
        ex1 = bx1 > qx1 ? bx1 : qx1
        ey1 = by1 > qy1 ? by1 : qy1

        ovl_enl = 0.0
        j = 0
        while j < n
          if j != i
            other = bptr[j]
            ox0 = other.min_x; ox1 = other.max_x
            ox_a = (ex1 < ox1 ? ex1 : ox1) - (ex0 > ox0 ? ex0 : ox0)
            if ox_a > 0.0
              oy0 = other.min_y; oy1 = other.max_y
              oy_a = (ey1 < oy1 ? ey1 : oy1) - (ey0 > oy0 ? ey0 : oy0)
              if oy_a > 0.0
                ovl_enl += ox_a * oy_a
                ox_b = (bx1 < ox1 ? bx1 : ox1) - (bx0 > ox0 ? bx0 : ox0)
                if ox_b > 0.0
                  oy_b = (by1 < oy1 ? by1 : oy1) - (by0 > oy0 ? by0 : oy0)
                  ovl_enl -= ox_b * oy_b if oy_b > 0.0
                end
                break if ovl_enl > best_ovl_enl
              end
            end
          end
          j += 1
        end

        if ovl_enl <= best_ovl_enl
          area_enl = (ex1 - ex0) * (ey1 - ey0) - area_before
          if ovl_enl < best_ovl_enl ||
             (ovl_enl == best_ovl_enl && (area_enl < best_area_enl ||
             (area_enl == best_area_enl && area_before < best_area)))
            best_idx = i
            best_ovl_enl = ovl_enl
            best_area_enl = area_enl
            best_area = area_before
          end
        end
        i += 1
      end
      return best_idx
    end

    best_idx = 0
    best_enl = Float64::INFINITY
    best_area = Float64::INFINITY
    i = 0
    while i < n
      bb = bptr[i]
      bx0 = bb.min_x; by0 = bb.min_y; bx1 = bb.max_x; by1 = bb.max_y
      area_before = (bx1 - bx0) * (by1 - by0)
      ex0 = bx0 < qx0 ? bx0 : qx0
      ey0 = by0 < qy0 ? by0 : qy0
      ex1 = bx1 > qx1 ? bx1 : qx1
      ey1 = by1 > qy1 ? by1 : qy1
      enl = (ex1 - ex0) * (ey1 - ey0) - area_before
      if enl < best_enl || (enl == best_enl && area_before < best_area)
        best_idx = i
        best_enl = enl
        best_area = area_before
      end
      i += 1
    end
    best_idx
  end

  @[AlwaysInline]
  private def overlap_area(a : BBox, b : BBox) : Float64
    ox = (a.max_x < b.max_x ? a.max_x : b.max_x) - (a.min_x > b.min_x ? a.min_x : b.min_x)
    return 0.0 if ox <= 0.0
    oy = (a.max_y < b.max_y ? a.max_y : b.max_y) - (a.min_y > b.min_y ? a.min_y : b.min_y)
    oy <= 0.0 ? 0.0 : ox * oy
  end

  @[AlwaysInline]
  private def margin(b : BBox) : Float64
    (b.max_x - b.min_x) + (b.max_y - b.min_y)
  end

  @[AlwaysInline]
  private def sort_indices_x(optr : Pointer(Int32), bptr : Pointer(BBox), n : Int32) : Nil
    i = 0
    while i < n
      optr[i] = i
      i += 1
    end
    i = 1
    while i < n
      key = optr[i]
      bk = bptr[key]
      k1 = bk.min_x
      k2 = bk.max_x
      j = i - 1
      while j >= 0
        oj = optr[j]
        bj = bptr[oj]
        break unless bj.min_x > k1 || (bj.min_x == k1 && bj.max_x > k2)
        optr[j + 1] = oj
        j -= 1
      end
      optr[j + 1] = key
      i += 1
    end
  end

  @[AlwaysInline]
  private def sort_indices_y(optr : Pointer(Int32), bptr : Pointer(BBox), n : Int32) : Nil
    i = 0
    while i < n
      optr[i] = i
      i += 1
    end
    i = 1
    while i < n
      key = optr[i]
      bk = bptr[key]
      k1 = bk.min_y
      k2 = bk.max_y
      j = i - 1
      while j >= 0
        oj = optr[j]
        bj = bptr[oj]
        break unless bj.min_y > k1 || (bj.min_y == k1 && bj.max_y > k2)
        optr[j + 1] = oj
        j -= 1
      end
      optr[j + 1] = key
      i += 1
    end
  end

  private def evaluate_axis_split_ptr(
    bptr : Pointer(BBox),
    optr : Pointer(Int32),
    prefix : Pointer(BBox),
    suffix : Pointer(BBox),
    n : Int32,
  ) : {Float64, Int32}
    cur = bptr[optr[0]]
    prefix[0] = cur
    i = 1
    while i < n
      cur = cur.expand_unchecked(bptr[optr[i]])
      prefix[i] = cur
      i += 1
    end

    cur = bptr[optr[n - 1]]
    suffix[n - 1] = cur
    i = n - 2
    while i >= 0
      cur = cur.expand_unchecked(bptr[optr[i]])
      suffix[i] = cur
      i -= 1
    end

    total_margin = 0.0
    best_k = @min_entries
    best_ovl = Float64::INFINITY
    best_area = Float64::INFINITY

    k = @min_entries
    max_k = n - @min_entries
    while k <= max_k
      b1 = prefix[k - 1]
      b2 = suffix[k]
      total_margin += margin(b1) + margin(b2)
      ovl = overlap_area(b1, b2)
      a = b1.area_unchecked + b2.area_unchecked
      if ovl < best_ovl || (ovl == best_ovl && a < best_area)
        best_ovl = ovl
        best_area = a
        best_k = k
      end
      k += 1
    end

    {total_margin, best_k}
  end

  private def rstar_split_order_into(bptr : Pointer(BBox), n : Int32, out_order : Pointer(Int32)) : Int32
    if n <= 36
      ox_buf = uninitialized StaticArray(Int32, 36)
      oy_buf = uninitialized StaticArray(Int32, 36)
      pre_buf = uninitialized StaticArray(BBox, 36)
      suf_buf = uninitialized StaticArray(BBox, 36)

      ox = ox_buf.to_unsafe
      oy = oy_buf.to_unsafe
      sort_indices_x(ox, bptr, n)
      sort_indices_y(oy, bptr, n)

      margin_x, split_x = evaluate_axis_split_ptr(bptr, ox, pre_buf.to_unsafe, suf_buf.to_unsafe, n)
      margin_y, split_y = evaluate_axis_split_ptr(bptr, oy, pre_buf.to_unsafe, suf_buf.to_unsafe, n)

      if margin_x <= margin_y
        out_order.copy_from(ox, n)
        split_x
      else
        out_order.copy_from(oy, n)
        split_y
      end
    else
      ox_arr = Array(Int32).new(n) { |i| i }
      ox_arr.sort! do |a, b|
        ba = bptr[a]; bb = bptr[b]
        cmp = ba.min_x <=> bb.min_x
        cmp != 0 ? cmp : (ba.max_x <=> bb.max_x)
      end
      oy_arr = Array(Int32).new(n) { |i| i }
      oy_arr.sort! do |a, b|
        ba = bptr[a]; bb = bptr[b]
        cmp = ba.min_y <=> bb.min_y
        cmp != 0 ? cmp : (ba.max_y <=> bb.max_y)
      end
      pre_arr = Pointer(BBox).malloc(n)
      suf_arr = Pointer(BBox).malloc(n)
      margin_x, split_x = evaluate_axis_split_ptr(bptr, ox_arr.to_unsafe, pre_arr, suf_arr, n)
      margin_y, split_y = evaluate_axis_split_ptr(bptr, oy_arr.to_unsafe, pre_arr, suf_arr, n)

      if margin_x <= margin_y
        out_order.copy_from(ox_arr.to_unsafe, n)
        split_x
      else
        out_order.copy_from(oy_arr.to_unsafe, n)
        split_y
      end
    end
  end

  private def split_leaf(node : Node(T)) : Node(T)
    n = node.count
    sibling = Node(T).new(leaf: true, capacity: @max_entries + 1)

    if n <= 36
      order_buf = uninitialized StaticArray(Int32, 36)
      old_bb = uninitialized StaticArray(BBox, 36)
      old_vals = uninitialized StaticArray(T, 36)

      split_k = rstar_split_order_into(node.bboxes, n, order_buf.to_unsafe)
      old_bb.to_unsafe.copy_from(node.bboxes, n)
      old_vals.to_unsafe.copy_from(node.values, n)

      redistribute_leaf(node, sibling, order_buf.to_unsafe, split_k, n, old_bb.to_unsafe, old_vals.to_unsafe)
    else
      h_order = Pointer(Int32).malloc(n)
      split_k = rstar_split_order_into(node.bboxes, n, h_order)
      h_bb = Pointer(BBox).malloc(n)
      h_vals = Pointer(T).malloc(n)
      h_bb.copy_from(node.bboxes, n)
      h_vals.copy_from(node.values, n)

      redistribute_leaf(node, sibling, h_order, split_k, n, h_bb, h_vals)
    end

    sibling
  end

  @[AlwaysInline]
  private def redistribute_leaf(
    node : Node(T),
    sibling : Node(T),
    order : Pointer(Int32),
    split_k : Int32,
    n : Int32,
    old_bb : Pointer(BBox),
    old_vals : Pointer(T),
  ) : Nil
    nbb = node.bboxes; nvals = node.values
    b_min_x = Float64::INFINITY; b_min_y = Float64::INFINITY
    b_max_x = -Float64::INFINITY; b_max_y = -Float64::INFINITY
    i = 0
    while i < split_k
      idx = order[i]
      bb = old_bb[idx]
      nbb[i] = bb
      nvals[i] = old_vals[idx]
      b_min_x = bb.min_x if bb.min_x < b_min_x
      b_min_y = bb.min_y if bb.min_y < b_min_y
      b_max_x = bb.max_x if bb.max_x > b_max_x
      b_max_y = bb.max_y if bb.max_y > b_max_y
      i += 1
    end
    (nvals + split_k).clear(n - split_k)
    node.count = split_k
    node.bbox = BBox.new(b_min_x, b_min_y, b_max_x, b_max_y)

    sbb = sibling.bboxes; svals = sibling.values
    b_min_x = Float64::INFINITY; b_min_y = Float64::INFINITY
    b_max_x = -Float64::INFINITY; b_max_y = -Float64::INFINITY
    j = 0
    while i < n
      idx = order[i]
      bb = old_bb[idx]
      sbb[j] = bb
      svals[j] = old_vals[idx]
      b_min_x = bb.min_x if bb.min_x < b_min_x
      b_min_y = bb.min_y if bb.min_y < b_min_y
      b_max_x = bb.max_x if bb.max_x > b_max_x
      b_max_y = bb.max_y if bb.max_y > b_max_y
      i += 1
      j += 1
    end
    sibling.count = j
    sibling.bbox = BBox.new(b_min_x, b_min_y, b_max_x, b_max_y)
  end

  private def split_internal(node : Node(T)) : Node(T)
    n = node.count
    sibling = Node(T).new(leaf: false, capacity: @max_entries + 1)

    if n <= 36
      order_buf = uninitialized StaticArray(Int32, 36)
      old_bb = uninitialized StaticArray(BBox, 36)
      old_ch = uninitialized StaticArray(Node(T), 36)

      split_k = rstar_split_order_into(node.bboxes, n, order_buf.to_unsafe)
      old_bb.to_unsafe.copy_from(node.bboxes, n)
      old_ch.to_unsafe.copy_from(node.children, n)

      redistribute_internal(node, sibling, order_buf.to_unsafe, split_k, n, old_bb.to_unsafe, old_ch.to_unsafe)
    else
      h_order = Pointer(Int32).malloc(n)
      split_k = rstar_split_order_into(node.bboxes, n, h_order)
      h_bb = Pointer(BBox).malloc(n)
      h_ch = Pointer(Node(T)).malloc(n)
      h_bb.copy_from(node.bboxes, n)
      h_ch.copy_from(node.children, n)

      redistribute_internal(node, sibling, h_order, split_k, n, h_bb, h_ch)
    end

    sibling
  end

  @[AlwaysInline]
  private def redistribute_internal(
    node : Node(T),
    sibling : Node(T),
    order : Pointer(Int32),
    split_k : Int32,
    n : Int32,
    old_bb : Pointer(BBox),
    old_ch : Pointer(Node(T)),
  ) : Nil
    nbb = node.bboxes; nch = node.children
    b_min_x = Float64::INFINITY; b_min_y = Float64::INFINITY
    b_max_x = -Float64::INFINITY; b_max_y = -Float64::INFINITY
    i = 0
    while i < split_k
      idx = order[i]
      bb = old_bb[idx]
      nbb[i] = bb
      nch[i] = old_ch[idx]
      b_min_x = bb.min_x if bb.min_x < b_min_x
      b_min_y = bb.min_y if bb.min_y < b_min_y
      b_max_x = bb.max_x if bb.max_x > b_max_x
      b_max_y = bb.max_y if bb.max_y > b_max_y
      i += 1
    end
    (nch + split_k).clear(n - split_k)
    node.count = split_k
    node.bbox = BBox.new(b_min_x, b_min_y, b_max_x, b_max_y)

    sbb = sibling.bboxes; sch = sibling.children
    b_min_x = Float64::INFINITY; b_min_y = Float64::INFINITY
    b_max_x = -Float64::INFINITY; b_max_y = -Float64::INFINITY
    j = 0
    while i < n
      idx = order[i]
      bb = old_bb[idx]
      sbb[j] = bb
      sch[j] = old_ch[idx]
      b_min_x = bb.min_x if bb.min_x < b_min_x
      b_min_y = bb.min_y if bb.min_y < b_min_y
      b_max_x = bb.max_x if bb.max_x > b_max_x
      b_max_y = bb.max_y if bb.max_y > b_max_y
      i += 1
      j += 1
    end
    sibling.count = j
    sibling.bbox = BBox.new(b_min_x, b_min_y, b_max_x, b_max_y)
  end
end
