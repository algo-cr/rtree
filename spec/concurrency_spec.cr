require "./spec_helper"

describe "RTree concurrent lock-free reads" do
  it "serves concurrent multi-fiber window, point, k-NN, and iteration queries identically" do
    rng = Random.new(9001)
    n = 1_500
    entries = Array({RTree::BBox, Int32}).new(n) do |i|
      cx = rng.rand * 200.0 - 100.0
      cy = rng.rand * 200.0 - 100.0
      hw = rng.rand * 3.0
      hh = rng.rand * 3.0
      {RTree::BBox.new(cx - hw, cy - hh, cx + hw, cy + hh), i}
    end
    tree = RTree(Int32).bulk_load(entries, max_entries: 16)

    qboxes = Array(RTree::BBox).new(20) do
      qx = rng.rand * 160.0 - 80.0
      qy = rng.rand * 160.0 - 80.0
      RTree::BBox.new(qx, qy, qx + 25.0, qy + 25.0)
    end
    expected_windows = qboxes.map { |qb| tree.query(qb).sort }

    qpts = Array({Float64, Float64}).new(20) do
      {rng.rand * 160.0 - 80.0, rng.rand * 160.0 - 80.0}
    end
    expected_points = qpts.map { |px, py| tree.query_point(px, py).sort }
    expected_knns = qpts.map { |px, py| tree.nearest(px, py, 10) }
    expected_bounds = tree.bounds

    fiber_count = 8
    done = Channel(Nil).new(fiber_count)
    errors = Channel(Exception).new(fiber_count)

    fiber_count.times do |f|
      spawn do
        begin
          25.times do |iter|
            idx = (f + iter) % qboxes.size
            w = tree.query(qboxes[idx]).sort
            raise "window mismatch" unless w == expected_windows[idx]

            px, py = qpts[idx]
            p = tree.query_point(px, py).sort
            raise "point mismatch" unless p == expected_points[idx]

            nn = tree.nearest(px, py, 10)
            raise "knn mismatch" unless nn == expected_knns[idx]

            raise "size mismatch" unless tree.size == n
            raise "bounds mismatch" unless tree.bounds == expected_bounds
            raise "empty mismatch" if tree.empty?

            if iter == 0
              count = 0
              tree.each { |_, _| count += 1 }
              raise "each count mismatch" unless count == n
            end

            Fiber.yield if (iter & 3) == 0
          end
        rescue ex
          errors.send(ex)
        ensure
          done.send(nil)
        end
      end
    end

    fiber_count.times { done.receive }

    select
    when ex = errors.receive
      fail("Concurrent reader fiber failed: #{ex.class}: #{ex.message}")
    else
      # all fibers matched
    end
  end

  {% if flag?(:execution_context) %}
    it "serves true parallel OS-thread read queries under ExecutionContext::Parallel" do
      ctx = Fiber::ExecutionContext::Parallel.new("rtree-parallel-readers", maximum: 4)
      rng = Random.new(202612)
      n = 2_000
      entries = Array({RTree::BBox, Int32}).new(n) do |i|
        cx = rng.rand * 300.0 - 150.0
        cy = rng.rand * 300.0 - 150.0
        bb = if i.even?
               RTree::BBox.from_point(cx, cy)
             else
               RTree::BBox.new(cx, cy, cx + rng.rand * 4.0, cy + rng.rand * 4.0)
             end
        {bb, i}
      end
      tree = RTree(Int32).bulk_load(entries, max_entries: 16)

      qboxes = Array(RTree::BBox).new(32) do
        qx = rng.rand * 250.0 - 125.0
        qy = rng.rand * 250.0 - 125.0
        RTree::BBox.new(qx, qy, qx + 30.0, qy + 30.0)
      end
      expected_windows = qboxes.map { |qb| tree.query(qb).sort }

      qpts = Array({Float64, Float64}).new(32) do
        {rng.rand * 250.0 - 125.0, rng.rand * 250.0 - 125.0}
      end
      expected_knns = qpts.map { |px, py| tree.nearest(px, py, 16) }
      expected_knns_large = qpts.map { |px, py| tree.nearest(px, py, 40) }

      worker_count = 8
      done = Channel(Nil).new(worker_count)
      errors = Channel(Exception).new(worker_count)

      worker_count.times do |w|
        ctx.spawn do
          begin
            40.times do |iter|
              idx = (w * 7 + iter) % qboxes.size
              actual_w = tree.query(qboxes[idx]).sort
              raise "parallel window mismatch" unless actual_w == expected_windows[idx]

              px, py = qpts[idx]
              actual_nn = tree.nearest(px, py, 16)
              raise "parallel knn-16 mismatch" unless actual_nn == expected_knns[idx]

              if iter % 5 == 0
                actual_nn40 = tree.nearest(px, py, 40)
                raise "parallel knn-40 mismatch" unless actual_nn40 == expected_knns_large[idx]
              end
            end
          rescue ex
            errors.send(ex)
          ensure
            done.send(nil)
          end
        end
      end

      worker_count.times { done.receive }

      select
      when ex = errors.receive
        fail("Parallel reader failed: #{ex.class}: #{ex.message}")
      else
        # all parallel threads matched
      end
    end
  {% end %}
end
