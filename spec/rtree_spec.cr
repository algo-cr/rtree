require "./spec_helper"

private def verify_knn_against_brute(
  tree : RTree(Int32),
  items : Array({RTree::BBox, Int32}),
  px : Float64,
  py : Float64,
  k : Int32,
)
  brute = items.map { |bb, id| {id, bb.min_dist(px, py)} }
    .sort_by { |_, d| d }
    .first(k)
  actual = tree.nearest(px, py, k)

  expected_count = Math.min(k, items.size)
  actual.size.should eq(expected_count)
  expected_count.times do |idx|
    actual[idx][1].should be_close(brute[idx][1], 1e-9)
  end
  return if expected_count == 0

  # Distances must be monotonically non-decreasing
  (1...actual.size).each do |idx|
    actual[idx][1].should be >= actual[idx - 1][1] - 1e-12
  end

  # All returned IDs must be unique and within the k-th distance threshold (allowing ties)
  actual_ids = actual.map(&.[0])
  actual_ids.uniq.size.should eq(expected_count)
  kth_dist = brute.last[1]
  allowed = Set(Int32).new
  items.each do |bb, id|
    allowed << id if bb.min_dist(px, py) <= kth_dist + 1e-12
  end
  actual_ids.each { |id| allowed.includes?(id).should be_true }
end

describe RTree do
  it "matches brute-force window, point, and k-NN queries across 3,200 random boxes (STR bulk_load)" do
    rng = Random.new(20260420)
    n = 3_200
    entries = Array({RTree::BBox, Int32}).new(n) do |i|
      cx = rng.rand * 400.0 - 200.0
      cy = rng.rand * 400.0 - 200.0
      bb = case i % 4
           when 0
             RTree::BBox.from_point(cx, cy)
           when 1
             RTree::BBox.new(cx, cy, cx + rng.rand * 4.0, cy) # horizontal segment
           when 2
             RTree::BBox.new(cx, cy, cx, cy + rng.rand * 4.0) # vertical segment
           else
             hw = rng.rand * 5.0
             hh = rng.rand * 5.0
             RTree::BBox.new(cx - hw, cy - hh, cx + hw, cy + hh)
           end
      {bb, i}
    end

    tree = RTree(Int32).bulk_load(entries, max_entries: 16)
    tree.size.should eq(n)
    tree.empty?.should be_false

    # Bounds match exact union of all boxes
    expected_bounds = entries.reduce(RTree::BBox.empty) { |acc, (bb, _)| acc.expand(bb) }
    tree.bounds.should eq(expected_bounds)

    # each visits every entry exactly once
    visited = Array(Int32).new(n)
    tree.each { |_, id| visited << id }
    visited.sort.should eq((0...n).to_a)

    # 40 random window queries
    40.times do
      qx1 = rng.rand * 360.0 - 180.0
      qy1 = rng.rand * 360.0 - 180.0
      qbox = RTree::BBox.new(qx1, qy1, qx1 + rng.rand * 50.0, qy1 + rng.rand * 50.0)
      expected = entries.compact_map { |bb, id| bb.intersects?(qbox) ? id : nil }.sort
      tree.query(qbox).sort.should eq(expected)
    end

    # 25 point queries (including exact entry corners and random points)
    25.times do |idx|
      px, py = if idx < 10
                 bb = entries[idx * 300][0]
                 {bb.min_x, bb.min_y}
               else
                 {rng.rand * 360.0 - 180.0, rng.rand * 360.0 - 180.0}
               end
      expected = entries.compact_map { |bb, id| bb.contains?(px, py) ? id : nil }.sort
      tree.query_point(px, py).sort.should eq(expected)
    end

    # k-NN across both inline-heap (k <= 32) and heap-backed (k > 32) paths
    [1, 5, 10, 32, 48].each do |k|
      4.times do
        px = rng.rand * 420.0 - 210.0
        py = rng.rand * 420.0 - 210.0
        verify_knn_against_brute(tree, entries, px, py, k)
      end
    end
  end

  it "matches brute-force window, point, and k-NN queries across 3,200 dynamically inserted boxes" do
    rng = Random.new(4242)
    n = 3_200
    tree = RTree(Int32).new(max_entries: 16)
    entries = Array({RTree::BBox, Int32}).new(n)

    n.times do |i|
      cx = rng.rand * 300.0 - 150.0
      cy = rng.rand * 300.0 - 150.0
      bb = if i.even?
             RTree::BBox.from_point(cx, cy)
           else
             hw = rng.rand * 4.0
             hh = rng.rand * 4.0
             RTree::BBox.new(cx - hw, cy - hh, cx + hw, cy + hh)
           end
      tree.insert(bb, i)
      entries << {bb, i}
    end

    tree.size.should eq(n)
    expected_bounds = entries.reduce(RTree::BBox.empty) { |acc, (bb, _)| acc.expand(bb) }
    tree.bounds.should eq(expected_bounds)

    30.times do
      qx = rng.rand * 280.0 - 140.0
      qy = rng.rand * 280.0 - 140.0
      qb = RTree::BBox.new(qx, qy, qx + rng.rand * 45.0, qy + rng.rand * 45.0)
      expected = entries.compact_map { |bb, id| bb.intersects?(qb) ? id : nil }.sort
      tree.query(qb).sort.should eq(expected)
    end

    15.times do
      px = rng.rand * 280.0 - 140.0
      py = rng.rand * 280.0 - 140.0
      expected = entries.compact_map { |bb, id| bb.contains?(px, py) ? id : nil }.sort
      tree.query_point(px, py).sort.should eq(expected)
    end

    [1, 10, 25, 40].each do |k|
      3.times do
        px = rng.rand * 320.0 - 160.0
        py = rng.rand * 320.0 - 160.0
        verify_knn_against_brute(tree, entries, px, py, k)
      end
    end
  end

  it "handles deep multi-level splits (max_entries: 4) and large fanout (max_entries: 40)" do
    [4, 40].each do |fanout|
      rng = Random.new(1337 + fanout)
      tree = RTree(Int32).new(max_entries: fanout)
      tree.max_entries.should eq(fanout)
      tree.min_entries.should eq(Math.max(2, (fanout * 2) // 5))
      entries = Array({RTree::BBox, Int32}).new(400)

      400.times do |i|
        x = rng.rand * 100.0
        y = rng.rand * 100.0
        bb = RTree::BBox.new(x, y, x + rng.rand * 5.0, y + rng.rand * 5.0)
        tree.insert(bb, i)
        entries << {bb, i}
      end

      tree.size.should eq(400)

      15.times do
        qbox = RTree::BBox.new(rng.rand * 80.0, rng.rand * 80.0, 100.0, 100.0)
        expected = entries.compact_map { |bb, id| bb.intersects?(qbox) ? id : nil }.sort
        tree.query(qbox).sort.should eq(expected)
      end

      verify_knn_against_brute(tree, entries, 50.0, 50.0, 12)
      verify_knn_against_brute(tree, entries, -10.0, 110.0, 45)
    end
  end

  it "maintains balance and exactness across CondenseTree deletions down to empty and reinsertion" do
    rng = Random.new(2026)
    entries = Array({RTree::BBox, Int32}).new(600) do |i|
      cx = rng.rand * 200.0 - 100.0
      cy = rng.rand * 200.0 - 100.0
      bb = RTree::BBox.new(cx, cy, cx + rng.rand * 4.0, cy + rng.rand * 4.0)
      {bb, i}
    end

    tree = RTree(Int32).bulk_load(entries, max_entries: 6)
    tree.size.should eq(600)

    # Delete half in shuffled order to exercise multi-level underflows and orphan reinsertions
    order = (0...600).to_a.shuffle(rng)
    to_delete = order[0, 300]
    deleted_set = to_delete.to_set

    to_delete.each do |idx|
      bb, id = entries[idx]
      tree.delete(bb, id).should be_true
      tree.delete(bb, id).should be_false
    end

    remaining = entries.reject { |_, id| deleted_set.includes?(id) }
    tree.size.should eq(300)
    expected_bounds = remaining.reduce(RTree::BBox.empty) { |acc, (bb, _)| acc.expand(bb) }
    tree.bounds.should eq(expected_bounds)

    20.times do
      qx = rng.rand * 160.0 - 80.0
      qy = rng.rand * 160.0 - 80.0
      qb = RTree::BBox.new(qx, qy, qx + 35.0, qy + 35.0)
      expected = remaining.compact_map { |bb, id| bb.intersects?(qb) ? id : nil }.sort
      tree.query(qb).sort.should eq(expected)
    end

    verify_knn_against_brute(tree, remaining, 12.5, -34.0, 15)

    # Delete all remaining entries down to 0
    remaining.each { |bb, id| tree.delete(bb, id).should be_true }
    tree.size.should eq(0)
    tree.empty?.should be_true
    tree.bounds.empty?.should be_true
    tree.query(RTree::BBox.new(-200.0, -200.0, 200.0, 200.0)).should be_empty
    tree.nearest(0.0, 0.0, 5).should be_empty

    # Tree remains usable for fresh inserts after draining to empty
    bb = RTree::BBox.new(1.0, 2.0, 3.0, 4.0)
    tree.insert(bb, 999)
    tree.size.should eq(1)
    tree.bounds.should eq(bb)
    tree.query_point(2.0, 3.0).should eq([999])
  end

  it "handles degenerate boxes, duplicate points, NaN/empty queries, and clear" do
    # 1. Duplicate identical points exceeding max_entries (forces splits on zero-extent boxes)
    dup_tree = RTree(Int32).new(max_entries: 4)
    origin = RTree::BBox.from_point(7.5, -3.25)
    64.times { |i| dup_tree.insert(origin, i) }
    dup_tree.size.should eq(64)
    dup_tree.bounds.should eq(origin)
    dup_tree.query_point(7.5, -3.25).sort.should eq((0...64).to_a)
    dup_tree.query_point(7.5001, -3.25).should be_empty

    nn = dup_tree.nearest(7.5, -3.25, 10)
    nn.size.should eq(10)
    nn.each { |_, dist| dist.should eq(0.0) }

    # Duplicate value with same bbox: delete removes one at a time
    dup_tree.insert(origin, 0)
    dup_tree.size.should eq(65)
    dup_tree.delete(origin, 0).should be_true
    dup_tree.size.should eq(64)
    dup_tree.query_point(7.5, -3.25).count(0).should eq(1)
    dup_tree.delete(origin, 0).should be_true
    dup_tree.query_point(7.5, -3.25).count(0).should eq(0)

    # Bulk-load duplicate identical points
    bulk_dups = Array({RTree::BBox, Int32}).new(50) { |i| {origin, i} }
    bulk_dup_tree = RTree(Int32).bulk_load(bulk_dups, max_entries: 4)
    bulk_dup_tree.size.should eq(50)
    bulk_dup_tree.query_point(7.5, -3.25).sort.should eq((0...50).to_a)

    # 2. Empty tree & boundary / NaN queries
    empty = RTree(String).new
    empty.size.should eq(0)
    empty.empty?.should be_true
    empty.bounds.empty?.should be_true
    empty.query(RTree::BBox.new(0.0, 0.0, 1.0, 1.0)).should be_empty
    empty.query_point(0.0, 0.0).should be_empty
    empty.nearest(0.0, 0.0, 5).should be_empty
    empty.delete(RTree::BBox.from_point(0.0, 0.0), "a").should be_false

    called = 0
    empty.each { |_, _| called += 1 }
    called.should eq(0)

    # Non-empty tree with empty/NaN query inputs
    dup_tree.query(RTree::BBox.empty).should be_empty
    dup_tree.query(RTree::BBox.new(Float64::NAN, 0.0, 10.0, 10.0)).should be_empty
    dup_tree.query(RTree::BBox.new(10.0, 0.0, 5.0, 10.0)).should be_empty
    dup_tree.query_point(Float64::NAN, -3.25).should be_empty
    dup_tree.query_point(7.5, Float64::NAN).should be_empty
    dup_tree.nearest(Float64::NAN, 0.0, 5).should be_empty
    dup_tree.nearest(0.0, Float64::NAN, 5).should be_empty
    dup_tree.nearest(0.0, 0.0, 0).should be_empty
    dup_tree.nearest(0.0, 0.0, -3).should be_empty
    dup_tree.nearest(0.0, 0.0, 500).size.should eq(dup_tree.size)
    dup_tree.delete(RTree::BBox.empty, 1).should be_false
    dup_tree.delete(RTree::BBox.new(Float64::NAN, 0.0, 1.0, 1.0), 1).should be_false

    # 3. Clear resets tree completely
    dup_tree.clear
    dup_tree.size.should eq(0)
    dup_tree.empty?.should be_true
    dup_tree.bounds.empty?.should be_true
    dup_tree.query_point(7.5, -3.25).should be_empty
  end

  it "validates constructor arguments and bounding boxes on insert and bulk_load" do
    expect_raises(ArgumentError) { RTree(Int32).new(max_entries: 3) }
    expect_raises(ArgumentError) { RTree(Int32).new(max_entries: 0) }
    expect_raises(ArgumentError) { RTree(Int32).bulk_load([] of {RTree::BBox, Int32}, max_entries: 2) }

    tree = RTree(Int32).new
    expect_raises(ArgumentError) { tree.insert(RTree::BBox.empty, 1) }
    expect_raises(ArgumentError) { tree.insert(RTree::BBox.new(5.0, 0.0, 4.0, 1.0), 1) }
    expect_raises(ArgumentError) { tree.insert(RTree::BBox.new(0.0, 5.0, 1.0, 4.0), 1) }
    expect_raises(ArgumentError) { tree.insert(RTree::BBox.new(Float64::NAN, 0.0, 1.0, 1.0), 1) }
    expect_raises(ArgumentError) { tree.insert(RTree::BBox.new(0.0, Float64::NAN, 1.0, 1.0), 1) }
    expect_raises(ArgumentError) { tree.insert(RTree::BBox.new(0.0, 0.0, Float64::NAN, 1.0), 1) }
    expect_raises(ArgumentError) { tree.insert(RTree::BBox.new(0.0, 0.0, 1.0, Float64::NAN), 1) }

    expect_raises(ArgumentError) do
      RTree(Int32).bulk_load([{RTree::BBox.new(0.0, Float64::NAN, 1.0, 1.0), 1}])
    end
    expect_raises(ArgumentError) do
      RTree(Int32).bulk_load([{RTree::BBox.empty, 1}])
    end

    empty_bulk = RTree(Int32).bulk_load([] of {RTree::BBox, Int32})
    empty_bulk.empty?.should be_true
    empty_bulk.size.should eq(0)
  end

  it "supports non-primitive generic payload types" do
    tree = RTree(String).new(max_entries: 8)
    tree.insert(RTree::BBox.new(0.0, 0.0, 10.0, 10.0), "alpha")
    tree.insert(RTree::BBox.new(5.0, 5.0, 15.0, 15.0), "beta")
    tree.insert(RTree::BBox.new(20.0, 20.0, 30.0, 30.0), "gamma")

    tree.query_point(7.0, 7.0).sort.should eq(["alpha", "beta"])
    tree.nearest(25.0, 25.0, 1).should eq([{"gamma", 0.0}])
    tree.delete(RTree::BBox.new(5.0, 5.0, 15.0, 15.0), "beta").should be_true
    tree.query_point(7.0, 7.0).should eq(["alpha"])
  end
end
