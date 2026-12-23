require "json"
require "../src/rtree"

# Benchmark suite for RTree.
#
# Usage:
#   crystal build --release --no-debug -Dexecution_context bench/benchmark.cr -o bin/benchmark
#   ./bin/benchmark           # human-readable output
#   ./bin/benchmark --json    # machine-readable JSON output

struct BenchResult
  include JSON::Serializable

  getter name : String
  getter iterations : Int32
  getter min_ms : Float64
  getter median_ms : Float64
  getter p95_ms : Float64
  getter ops_per_sec : Float64
  getter items_per_sec : Float64
  getter unit : String

  def initialize(
    @name : String,
    @iterations : Int32,
    @min_ms : Float64,
    @median_ms : Float64,
    @p95_ms : Float64,
    @ops_per_sec : Float64,
    @items_per_sec : Float64,
    @unit : String,
  )
  end
end

struct BenchReport
  include JSON::Serializable

  getter shard : String
  getter version : String
  getter crystal : String
  getter benchmarks : Array(BenchResult)

  def initialize(
    @shard : String,
    @version : String,
    @crystal : String,
    @benchmarks : Array(BenchResult),
  )
  end
end

def run_bench(
  name : String,
  items_per_iter : Int64,
  unit : String,
  warmup : Int32 = 2,
  iterations : Int32 = 10,
  &
) : BenchResult
  warmup.times { yield }

  samples = Array(Float64).new(iterations)
  iterations.times do
    t0 = Time.instant
    yield
    samples << (Time.instant - t0).total_milliseconds
  end

  samples.sort!
  min_ms = samples.first
  median_ms = if samples.size.odd?
                samples[samples.size // 2]
              else
                (samples[samples.size // 2 - 1] + samples[samples.size // 2]) / 2.0
              end
  p95_idx = Math.min(samples.size - 1, ((samples.size - 1) * 0.95).ceil.to_i)
  p95_ms = samples[p95_idx]

  safe_median = median_ms > 0.0 ? median_ms : 1e-6
  ops_per_sec = 1000.0 / safe_median
  items_per_sec = items_per_iter.to_f64 * ops_per_sec

  BenchResult.new(
    name: name,
    iterations: iterations,
    min_ms: min_ms.round(3),
    median_ms: median_ms.round(3),
    p95_ms: p95_ms.round(3),
    ops_per_sec: ops_per_sec.round(1),
    items_per_sec: items_per_sec.round(1),
    unit: unit,
  )
end

def emit_report(report : BenchReport, json_mode : Bool) : Nil
  if json_mode
    puts report.to_pretty_json
  else
    puts "Benchmark Report: #{report.shard} v#{report.version} (Crystal #{report.crystal})"
    puts sprintf("%-28s %6s %10s %10s %10s %12s %16s %s",
      "Name", "Iters", "Min(ms)", "Med(ms)", "P95(ms)", "Ops/s", "Throughput", "Unit")
    puts "-" * 108
    report.benchmarks.each do |b|
      puts sprintf("%-28s %6d %10.3f %10.3f %10.3f %12.1f %16.1f %s",
        b.name, b.iterations, b.min_ms, b.median_ms, b.p95_ms, b.ops_per_sec, b.items_per_sec, b.unit)
    end
  end
end

json_mode = ARGV.includes?("--json")
results = [] of BenchResult
sink = 0.0

# --- 1. bulk_load_50k ---
begin
  rng = Random::PCG32.new(2026_u64)
  num_entries = 50_000
  entries = Array({RTree::BBox, Int32}).new(num_entries) do |i|
    cx = rng.next_float * 1000.0 - 500.0
    cy = rng.next_float * 1000.0 - 500.0
    bb = if i.even?
           RTree::BBox.from_point(cx, cy)
         else
           hw = rng.next_float * 2.5
           hh = rng.next_float * 2.5
           RTree::BBox.new(cx - hw, cy - hh, cx + hw, cy + hh)
         end
    {bb, i}
  end

  results << run_bench("bulk_load_50k", num_entries.to_i64, "entries/s", warmup: 1, iterations: 8) do
    tree = RTree(Int32).bulk_load(entries, max_entries: 16)
    sink += tree.size.to_f64
  end
end

# --- 2. dynamic_insert_10k ---
begin
  rng = Random::PCG32.new(4242_u64)
  num_entries = 10_000
  entries = Array({RTree::BBox, Int32}).new(num_entries) do |i|
    cx = rng.next_float * 500.0 - 250.0
    cy = rng.next_float * 500.0 - 250.0
    bb = if i.even?
           RTree::BBox.from_point(cx, cy)
         else
           hw = rng.next_float * 2.0
           hh = rng.next_float * 2.0
           RTree::BBox.new(cx - hw, cy - hh, cx + hw, cy + hh)
         end
    {bb, i}
  end

  results << run_bench("dynamic_insert_10k", num_entries.to_i64, "inserts/s", warmup: 1, iterations: 8) do
    tree = RTree(Int32).new(max_entries: 16)
    entries.each { |bb, id| tree.insert(bb, id) }
    sink += tree.size.to_f64
  end
end

# --- 3. window_query_5k & 4. knn10_2k ---
begin
  rng = Random::PCG32.new(1337_u64)
  num_indexed = 20_000
  entries = Array({RTree::BBox, Int32}).new(num_indexed) do |i|
    cx = rng.next_float * 200.0 - 100.0
    cy = rng.next_float * 200.0 - 100.0
    bb = if i.even?
           RTree::BBox.from_point(cx, cy)
         else
           hw = rng.next_float * 1.5
           hh = rng.next_float * 1.5
           RTree::BBox.new(cx - hw, cy - hh, cx + hw, cy + hh)
         end
    {bb, i}
  end
  tree = RTree(Int32).bulk_load(entries, max_entries: 16)

  qboxes = Array(RTree::BBox).new(5_000) do
    qx = rng.next_float * 190.0 - 95.0
    qy = rng.next_float * 190.0 - 95.0
    qw = 2.0 + rng.next_float * 8.0
    qh = 2.0 + rng.next_float * 8.0
    RTree::BBox.new(qx, qy, qx + qw, qy + qh)
  end

  results << run_bench("window_query_5k", qboxes.size.to_i64, "queries/s", warmup: 2, iterations: 12) do
    hits = 0_i64
    qboxes.each do |qb|
      hits += tree.query(qb).size.to_i64
    end
    raise "Expected window query hits" unless hits > 0_i64
    sink += hits.to_f64
  end

  knn_pts = Array({Float64, Float64}).new(2_000) do
    {rng.next_float * 200.0 - 100.0, rng.next_float * 200.0 - 100.0}
  end

  results << run_bench("knn10_2k", knn_pts.size.to_i64, "queries/s", warmup: 2, iterations: 12) do
    hits = 0_i64
    knn_pts.each do |px, py|
      hits += tree.nearest(px, py, 10).size.to_i64
    end
    raise "Expected kNN hits" unless hits == 20_000_i64
    sink += hits.to_f64
  end
end

raise "Unexpected sink" if sink.nan?
emit_report(BenchReport.new("rtree", RTree::VERSION, Crystal::VERSION, results), json_mode)
