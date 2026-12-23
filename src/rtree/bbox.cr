require "math"

class RTree(T)
  # Axis-aligned 2D bounding box.
  struct BBox
    getter min_x : Float64
    getter min_y : Float64
    getter max_x : Float64
    getter max_y : Float64

    def initialize(
      @min_x : Float64,
      @min_y : Float64,
      @max_x : Float64,
      @max_y : Float64,
    )
    end

    def self.empty : BBox
      new(Float64::INFINITY, Float64::INFINITY, -Float64::INFINITY, -Float64::INFINITY)
    end

    def self.from_point(x : Float64, y : Float64) : BBox
      new(x, y, x, y)
    end

    @[AlwaysInline]
    def empty? : Bool
      !(@min_x <= @max_x && @min_y <= @max_y)
    end

    @[AlwaysInline]
    def intersects?(other : BBox) : Bool
      return false if empty? || other.empty?
      !(other.max_x < @min_x || other.min_x > @max_x ||
        other.max_y < @min_y || other.min_y > @max_y)
    end

    @[AlwaysInline]
    def contains?(x : Float64, y : Float64) : Bool
      return false if empty?
      x >= @min_x && x <= @max_x && y >= @min_y && y <= @max_y
    end

    @[AlwaysInline]
    def contains_bbox?(other : BBox, eps : Float64 = 0.0) : Bool
      return false if empty? || other.empty?
      other.min_x >= @min_x - eps && other.max_x <= @max_x + eps &&
        other.min_y >= @min_y - eps && other.max_y <= @max_y + eps
    end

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

    @[AlwaysInline]
    def area : Float64
      return 0.0 if empty?
      dx = @max_x - @min_x
      dy = @max_y - @min_y
      (dx <= 0.0 || dy <= 0.0) ? 0.0 : dx * dy
    end

    @[AlwaysInline]
    def enlargement(other : BBox) : Float64
      expand(other).area - area
    end

    @[AlwaysInline]
    def min_dist_sq(x : Float64, y : Float64) : Float64
      return Float64::INFINITY if empty?
      min_dist_sq_unchecked(x, y)
    end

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

    @[AlwaysInline]
    protected def expand_unchecked(other : BBox) : BBox
      BBox.new(
        @min_x < other.min_x ? @min_x : other.min_x,
        @min_y < other.min_y ? @min_y : other.min_y,
        @max_x > other.max_x ? @max_x : other.max_x,
        @max_y > other.max_y ? @max_y : other.max_y
      )
    end

    @[AlwaysInline]
    protected def area_unchecked : Float64
      (@max_x - @min_x) * (@max_y - @min_y)
    end

    @[AlwaysInline]
    def min_dist(x : Float64, y : Float64) : Float64
      Math.sqrt(min_dist_sq(x, y))
    end
  end
end
