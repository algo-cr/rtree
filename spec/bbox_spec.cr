require "./spec_helper"

describe RTree::BBox do
  it "constructs standard, point, and empty bounding boxes" do
    bb = RTree::BBox.new(-10.0, -5.0, 20.0, 15.0)
    bb.min_x.should eq(-10.0)
    bb.min_y.should eq(-5.0)
    bb.max_x.should eq(20.0)
    bb.max_y.should eq(15.0)
    bb.empty?.should be_false
    bb.area.should be_close(600.0, 1e-12)

    pt = RTree::BBox.from_point(3.5, -2.25)
    pt.empty?.should be_false
    pt.min_x.should eq(3.5)
    pt.max_x.should eq(3.5)
    pt.min_y.should eq(-2.25)
    pt.max_y.should eq(-2.25)
    pt.area.should eq(0.0)

    empty = RTree::BBox.empty
    empty.empty?.should be_true
    empty.area.should eq(0.0)
    empty.min_dist_sq(0.0, 0.0).should eq(Float64::INFINITY)
    empty.min_dist(0.0, 0.0).should eq(Float64::INFINITY)

    inverted = RTree::BBox.new(5.0, 0.0, 4.0, 1.0)
    inverted.empty?.should be_true
    inverted.area.should eq(0.0)

    nan_bb = RTree::BBox.new(Float64::NAN, 0.0, 1.0, 1.0)
    nan_bb.empty?.should be_true
  end

  it "evaluates intersects?, contains?, and contains_bbox?" do
    a = RTree::BBox.new(0.0, 0.0, 10.0, 10.0)
    b = RTree::BBox.new(5.0, 5.0, 15.0, 15.0)
    touching = RTree::BBox.new(10.0, 10.0, 20.0, 20.0)
    disjoint = RTree::BBox.new(10.1, 0.0, 20.0, 10.0)
    inner = RTree::BBox.new(2.0, 2.0, 8.0, 8.0)

    a.intersects?(b).should be_true
    a.intersects?(touching).should be_true
    a.intersects?(disjoint).should be_false
    a.intersects?(RTree::BBox.empty).should be_false
    RTree::BBox.empty.intersects?(a).should be_false

    a.contains?(5.0, 5.0).should be_true
    a.contains?(0.0, 10.0).should be_true
    a.contains?(10.0001, 5.0).should be_false
    a.contains?(Float64::NAN, 5.0).should be_false
    RTree::BBox.empty.contains?(0.0, 0.0).should be_false

    a.contains_bbox?(inner).should be_true
    a.contains_bbox?(a).should be_true
    a.contains_bbox?(b).should be_false
    a.contains_bbox?(RTree::BBox.new(-1e-9, 0.0, 10.0, 10.0), eps: 1e-6).should be_true
    a.contains_bbox?(RTree::BBox.empty).should be_false
    RTree::BBox.empty.contains_bbox?(inner).should be_false
  end

  it "computes expand, enlargement, min_dist_sq, and min_dist" do
    a = RTree::BBox.new(0.0, 0.0, 4.0, 4.0)
    b = RTree::BBox.new(2.0, 3.0, 6.0, 8.0)

    expanded = a.expand(b)
    expanded.should eq(RTree::BBox.new(0.0, 0.0, 6.0, 8.0))
    a.enlargement(b).should be_close(48.0 - 16.0, 1e-12)

    RTree::BBox.empty.expand(a).should eq(a)
    a.expand(RTree::BBox.empty).should eq(a)

    # Interior and boundary points have distance 0
    a.min_dist_sq(2.0, 2.0).should eq(0.0)
    a.min_dist(4.0, 0.0).should eq(0.0)

    # Axis-aligned outside
    a.min_dist_sq(7.0, 2.0).should be_close(9.0, 1e-12)
    a.min_dist(7.0, 2.0).should be_close(3.0, 1e-12)

    # Diagonal outside (3-4-5 right triangle)
    a.min_dist_sq(7.0, 8.0).should be_close(25.0, 1e-12)
    a.min_dist(7.0, 8.0).should be_close(5.0, 1e-12)
    a.min_dist(-3.0, -4.0).should be_close(5.0, 1e-12)
  end
end
