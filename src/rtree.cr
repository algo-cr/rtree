require "math"
require "./rtree/bbox"
require "./rtree/tree"

# Generic 2D R\*-Tree spatial index with cache-local contiguous bounding-box
# storage, Sort-Tile-Recursive (STR) bulk loading, CondenseTree deletion, and
# branch-and-bound k-nearest-neighbor search.
#
# Each entry pairs an axis-aligned 2D bounding box (`RTree::BBox`) with a value
# of type `T`. Trees may be constructed incrementally via `#insert` (using
# R\*-Tree overlap-enlargement child selection and minimum-margin axis splits)
# or packed in O(N log N) time from an existing dataset via `.bulk_load`.
#
# ### Concurrency
#
# Read-only operations (`#query`, `#query_point`, `#nearest`, `#each`,
# `#bounds`, `#size`, `#empty?`) perform no mutations on the tree and are safe
# to invoke concurrently from multiple fibers or threads under
# `-Dexecution_context`. Mutating operations (`#insert`, `#delete`, `#clear`)
# require external synchronization if shared across fibers/threads.
#
# ### Example
#
# ```
# require "rtree"
#
# tree = RTree(String).new(max_entries: 16)
# tree.insert(RTree::BBox.new(0.0, 0.0, 10.0, 10.0), "park")
# tree.insert(RTree::BBox.from_point(5.0, 5.0), "fountain")
# tree.insert(RTree::BBox.new(20.0, 20.0, 30.0, 30.0), "museum")
#
# tree.query(RTree::BBox.new(4.0, 4.0, 12.0, 12.0)).sort # => ["fountain", "park"]
# tree.query_point(5.0, 5.0).sort                        # => ["fountain", "park"]
# tree.nearest(22.0, 22.0, 1)                            # => [{"museum", 0.0}]
#
# tree.delete(RTree::BBox.from_point(5.0, 5.0), "fountain") # => true
# tree.size                                                 # => 2
# ```
class RTree(T)
  # Semantic version of the `rtree` shard.
  VERSION = "1.0.0"
end
