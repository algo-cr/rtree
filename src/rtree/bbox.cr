require "math"

class RTree(T)
  # Immutable 2D axis-aligned bounding box represented by `min_x`, `min_y`,
  # `max_x`, and `max_y` `Float64` coordinates.
  #
  # A box is considered empty (`#empty? == true`) if `min_x > max_x`,
  # `min_y > max_y`, or any coordinate is `Float64::NAN`. Degenerate boxes such
  # as points (`min_x == max_x` and `min_y == max_y`) and line segments are
  # valid non-empty bounding boxes with zero area.
  #
  # ```
  # require "rtree"
  #
  # a = RTree::BBox.new(0.0, 0.0, 10.0, 10.0)
  # b = RTree::BBox.new(5.0, 5.0, 15.0, 15.0)
  #
  # a.intersects?(b)       # => true
  # a.contains?(5.0, 5.0)  # => true
  # a.expand(b)            # => RTree::BBox(@min_x=0.0, @min_y=0.0, @max_x=15.0, @max_y=15.0)
  # a.area                 # => 100.0
  # a.min_dist(13.0, 14.0) # => 5.0
  # ```
  struct BBox
    # Lower X bound of this bounding box.
    getter min_x : Float64

    # Lower Y bound of this bounding box.
    getter min_y : Float64

    # Upper X bound of this bounding box.
    getter max_x : Float64

    # Upper Y bound of this bounding box.
    getter max_y : Float64

    # Creates a new bounding box with the given coordinate extents.
    #
    # If `min_x > max_x`, `min_y > max_y`, or any coordinate is `NaN`, the
    # resulting box is considered empty (`#empty? == true`).
    #
    # ```
    # bb = RTree::BBox.new(-10.0, -5.0, 20.0, 15.0)
    # bb.area # => 600.0
    # ```
    def initialize(
      @min_x : Float64,
      @min_y : Float64,
      @max_x : Float64,
      @max_y : Float64,
    )
    end

    # Returns the sentinel empty bounding box with inverted infinite extents
    # `(+Inf, +Inf, -Inf, -Inf)`.
    #
    # Expanding `BBox.empty` with any non-empty box returns that box unchanged.
    #
    # ```
    # bb = RTree::BBox.empty
    # bb.empty? # => true
    # bb.area   # => 0.0
    # ```
    def self.empty : BBox
      new(Float64::INFINITY, Float64::INFINITY, -Float64::INFINITY, -Float64::INFINITY)
    end

    # Creates a degenerate zero-area bounding box representing the point `(x, y)`.
    #
    # ```
    # pt = RTree::BBox.from_point(3.5, -2.25)
    # pt.contains?(3.5, -2.25) # => true
    # pt.area                  # => 0.0
    # ```
    def self.from_point(x : Float64, y : Float64) : BBox
      new(x, y, x, y)
    end

    # Returns `true` if this bounding box is empty (`min_x > max_x`,
    # `min_y > max_y`, or any coordinate is `NaN`).
    #
    # ```
    # RTree::BBox.empty.empty?                   # => true
    # RTree::BBox.new(5.0, 0.0, 4.0, 1.0).empty? # => true
    # RTree::BBox.from_point(1.0, 2.0).empty?    # => false
    # ```
    @[AlwaysInline]
    def empty? : Bool
      !(@min_x <= @max_x && @min_y <= @max_y)
    end

    # Returns `true` if this bounding box intersects or touches `other` along
    # any edge or corner. Returns `false` if either box is empty.
    #
    # ```
    # a = RTree::BBox.new(0.0, 0.0, 10.0, 10.0)
    # a.intersects?(RTree::BBox.new(10.0, 10.0, 20.0, 20.0)) # => true
    # a.intersects?(RTree::BBox.new(11.0, 0.0, 20.0, 10.0))  # => false
    # ```
    @[AlwaysInline]
    def intersects?(other : BBox) : Bool
      return false if empty? || other.empty?
      !(other.max_x < @min_x || other.min_x > @max_x ||
        other.max_y < @min_y || other.min_y > @max_y)
    end

    # Returns `true` if the point `(x, y)` lies inside or on the boundary of
    # this bounding box. Returns `false` if this box is empty or if `x` or `y`
    # is `NaN`.
    #
    # ```
    # bb = RTree::BBox.new(0.0, 0.0, 10.0, 10.0)
    # bb.contains?(5.0, 5.0)  # => true
    # bb.contains?(0.0, 10.0) # => true
    # bb.contains?(11.0, 5.0) # => false
    # ```
    @[AlwaysInline]
    def contains?(x : Float64, y : Float64) : Bool
      return false if empty?
      x >= @min_x && x <= @max_x && y >= @min_y && y <= @max_y
    end

    # Returns `true` if `other` is completely contained within this bounding box
    # (expanded by optional tolerance `eps` on all sides). Returns `false` if
    # either box is empty.
    #
    # ```
    # outer = RTree::BBox.new(0.0, 0.0, 10.0, 10.0)
    # inner = RTree::BBox.new(2.0, 2.0, 8.0, 8.0)
    # outer.contains_bbox?(inner) # => true
    # ```
    @[AlwaysInline]
    def contains_bbox?(other : BBox, eps : Float64 = 0.0) : Bool
      return false if empty? || other.empty?
      other.min_x >= @min_x - eps && other.max_x <= @max_x + eps &&
        other.min_y >= @min_y - eps && other.max_y <= @max_y + eps
    end

    # Returns the minimum bounding box enclosing both `self` and `other`.
    #
    # If either box is empty, returns the other box unchanged.
    #
    # ```
    # a = RTree::BBox.new(0.0, 0.0, 4.0, 4.0)
    # b = RTree::BBox.new(2.0, 3.0, 6.0, 8.0)
    # a.expand(b) # => RTree::BBox(@min_x=0.0, @min_y=0.0, @max_x=6.0, @max_y=8.0)
    # ```
    @[AlwaysInline]
    def expand(other : BBox) : BBox
      return other if empty?
      return self if other.empty?
      BBox.new(
        @min_x < other.min_x ? @min_x : other.min_x,
        @min_y < other.min_y ? @min_y : other.min_y,
        @max_x > other.max_x ? @max_x : other.max_x,
        @max_y > other.max_y ? @max_y : other.max_y
      )
    end

    # Returns the 2D area `(max_x - min_x) * (max_y - min_y)` of this box, or
    # `0.0` if empty or degenerate.
    #
    # ```
    # RTree::BBox.new(0.0, 0.0, 4.0, 5.0).area # => 20.0
    # RTree::BBox.from_point(1.0, 2.0).area    # => 0.0
    # ```
    @[AlwaysInline]
    def area : Float64
      return 0.0 if empty?
      dx = @max_x - @min_x
      dy = @max_y - @min_y
      (dx <= 0.0 || dy <= 0.0) ? 0.0 : dx * dy
    end

    # Returns the increase in area required to expand this bounding box to
    # enclose `other`: `expand(other).area - area`.
    #
    # ```
    # a = RTree::BBox.new(0.0, 0.0, 4.0, 4.0)
    # b = RTree::BBox.new(2.0, 3.0, 6.0, 8.0)
    # a.enlargement(b) # => 32.0
    # ```
    @[AlwaysInline]
    def enlargement(other : BBox) : Float64
      expand(other).area - area
    end

    # Returns the squared minimum Euclidean distance from `(x, y)` to this
    # bounding box (`0.0` if `(x, y)` is inside or on the boundary, or
    # `Float64::INFINITY` if this box is empty).
    #
    # ```
    # bb = RTree::BBox.new(0.0, 0.0, 4.0, 4.0)
    # bb.min_dist_sq(7.0, 8.0) # => 25.0
    # bb.min_dist_sq(2.0, 2.0) # => 0.0
    # ```
    @[AlwaysInline]
    def min_dist_sq(x : Float64, y : Float64) : Float64
      return Float64::INFINITY if empty?
      min_dist_sq_unchecked(x, y)
    end

    # :nodoc:
    @[AlwaysInline]
    protected def min_dist_sq_unchecked(x : Float64, y : Float64) : Float64
      dx1 = @min_x - x
      dx2 = x - @max_x
      dx = 0.0
      dx = dx1 if dx1 > 0.0
      dx = dx2 if dx2 > 0.0
      dy1 = @min_y - y
      dy2 = y - @max_y
      dy = 0.0
      dy = dy1 if dy1 > 0.0
      dy = dy2 if dy2 > 0.0
      dx * dx + dy * dy
    end

    # :nodoc:
    @[AlwaysInline]
    protected def expand_unchecked(other : BBox) : BBox
      BBox.new(
        @min_x < other.min_x ? @min_x : other.min_x,
        @min_y < other.min_y ? @min_y : other.min_y,
        @max_x > other.max_x ? @max_x : other.max_x,
        @max_y > other.max_y ? @max_y : other.max_y
      )
    end

    # :nodoc:
    @[AlwaysInline]
    protected def area_unchecked : Float64
      (@max_x - @min_x) * (@max_y - @min_y)
    end

    # Returns the minimum Euclidean distance from `(x, y)` to this bounding box
    # (`0.0` if `(x, y)` is inside or on the boundary, or `Float64::INFINITY`
    # if this box is empty).
    #
    # ```
    # bb = RTree::BBox.new(0.0, 0.0, 4.0, 4.0)
    # bb.min_dist(7.0, 8.0) # => 5.0
    # bb.min_dist(2.0, 2.0) # => 0.0
    # ```
    @[AlwaysInline]
    def min_dist(x : Float64, y : Float64) : Float64
      Math.sqrt(min_dist_sq(x, y))
    end
  end
end
