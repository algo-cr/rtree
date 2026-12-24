# rtree

Zero-dependency pure-Crystal generic 2D **R\*-Tree** spatial index with cache-local contiguous bounding-box storage, **Sort-Tile-Recursive (STR)** bulk loading, **CondenseTree** deletion, and branch-and-bound **k-nearest-neighbor** search.

## Features

- **Zero third-party dependencies** — uses only Crystal stdlib (`math`).
- **Generic payload `RTree(T)`** — index any value type with `RTree::BBox` 2D axis-aligned bounding boxes.
- **STR bulk loading (`RTree.bulk_load`)** — packs tightly tiled, minimal-overlap trees in O(N log N) time.
- **Dynamic R\*-Tree insertions (`#insert`)** — overlap-enlargement child selection and topological minimum-margin axis splits.
- **Balanced deletions (`#delete`)** — CondenseTree underflow detection with orphan leaf reinsertion and root collapse.
- **Fast spatial queries** — cache-local window intersection (`#query`), point containment (`#query_point`), and branch-and-bound k-NN (`#nearest`) with an inline stack-allocated max-heap for `k <= 32`.
- **Lock-free concurrent reads** — read-only operations (`query`, `query_point`, `nearest`, `each`, `bounds`, `size`, `empty?`) perform no mutations and are safe to invoke concurrently across fibers and parallel OS threads under `-Dexecution_context`.

## Installation

Add the dependency to your `shard.yml`:

```yaml
dependencies:
  rtree:
    github: algo-cr/rtree
    version: ~> 1.0.0
```

Run `shards install`.

## Usage

```crystal
require "rtree"

# Dynamic R*-Tree insertion
tree = RTree(String).new(max_entries: 16)
tree.insert(RTree::BBox.new(0.0, 0.0, 10.0, 10.0), "park")
tree.insert(RTree::BBox.from_point(5.0, 5.0), "fountain")
tree.insert(RTree::BBox.new(20.0, 20.0, 30.0, 30.0), "museum")

# Window intersection query
hits = tree.query(RTree::BBox.new(4.0, 4.0, 12.0, 12.0))
hits.sort # => ["fountain", "park"]

# Point containment query
at_point = tree.query_point(5.0, 5.0)
at_point.sort # => ["fountain", "park"]

# k-Nearest neighbors: Array({T, Float64}) ordered by ascending Euclidean distance
nearest = tree.nearest(22.0, 22.0, 2)
nearest[0] # => {"museum", 0.0}
nearest[1] # => {"park", 16.97056274847714}

# Delete with CondenseTree rebalancing
tree.delete(RTree::BBox.from_point(5.0, 5.0), "fountain") # => true
tree.size                                                 # => 2

# STR bulk loading for static or initial datasets
entries = [
  {RTree::BBox.new(0.0, 0.0, 1.0, 1.0), 1},
  {RTree::BBox.new(2.0, 2.0, 3.0, 3.0), 2},
]
bulk = RTree(Int32).bulk_load(entries, max_entries: 16)
bulk.bounds # => RTree::BBox(@min_x=0.0, @min_y=0.0, @max_x=3.0, @max_y=3.0)
```

## API Overview

| Type / Method | Description |
| --- | --- |
| `RTree::BBox.new(min_x, min_y, max_x, max_y)` | 2D axis-aligned bounding box struct. |
| `RTree::BBox.from_point(x, y)` / `RTree::BBox.empty` | Degenerate point box and sentinel empty box. |
| `BBox#empty?`, `#intersects?`, `#contains?`, `#contains_bbox?` | Bounding-box predicates. |
| `BBox#expand`, `#area`, `#enlargement`, `#min_dist_sq`, `#min_dist` | Geometry and distance helpers. |
| `RTree(T).new(max_entries = 16)` | Create an empty R\*-Tree (`max_entries >= 4`). |
| `RTree(T).bulk_load(entries, max_entries = 16)` | Build a tightly packed R-Tree via Sort-Tile-Recursive (STR). |
| `#insert(bbox, value)` | Dynamically insert an entry with R\*-Tree splitting. |
| `#delete(bbox, value)` | Remove one matching entry and rebalance via CondenseTree. |
| `#query(bbox)` | Return all values whose bounding boxes intersect `bbox`. |
| `#query_point(x, y)` | Return all values whose bounding boxes contain `(x, y)`. |
| `#nearest(x, y, k)` | Return up to `k` nearest `{value, distance}` pairs. |
| `#each { \|bbox, value\| ... }` | Iterate all indexed entries. |
| `#bounds` / `#size` / `#empty?` / `#max_entries` / `#min_entries` / `#clear` | Tree metadata and reset. |

## Testing & Benchmarks

```bash
# Format check
crystal tool format --check src spec bench

# Run specs (standard & execution_context)
crystal spec --verbose
crystal spec -Dexecution_context --verbose

# Run release benchmarks
crystal build --release --no-debug -Dexecution_context bench/benchmark.cr -o bin/benchmark
./bin/benchmark
./bin/benchmark --json
```

### Sample Benchmark Results

Measured with `crystal build --release --no-debug -Dexecution_context` (Crystal 1.22.3, `max_entries=16`, Apple Silicon):

| Benchmark | Workload | Median | Throughput |
| --- | --- | ---: | ---: |
| `bulk_load_50k` | 50,000 entries (STR) | ~8.1 ms | ~6.2M entries/s |
| `dynamic_insert_10k` | 10,000 dynamic R\*-Tree inserts | ~8.0 ms | ~1.25M inserts/s |
| `window_query_5k` | 5,000 window queries (20K-entry tree) | ~2.0 ms | ~2.55M queries/s |
| `knn10_2k` | 2,000 k-NN-10 queries (20K-entry tree) | ~1.7 ms | ~1.2M queries/s |

## License

MIT License — see [LICENSE](LICENSE).
