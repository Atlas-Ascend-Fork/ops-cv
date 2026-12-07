# Factor Dependency Topology

## Solve Order


**level_0_anchors (anchor factors):**
  - `grid.dtype`  [domain: ['float16', 'float32']]
  - `platform.resources`  [domain: [[1, 12288], [4, 12288], [72, 253952]]]
  - `grid.shape`  [domain: [[1, 0, 1, 2], [1, 1, 1, 2], [1, 1, 3, 2], [1, 1, 4, 2], [1, 1, 5, 2], [1, 1, 37, 2], [1, 1, 71, 2], [1, 1, 256, 2], [1, 1, 257, 2], [1, 1, 384, 2], [1, 1, 385, 2], [1, 1, 512, 2], [1, 1, 513, 2], [1, 1, 768, 2], [1, 1, 769, 2], [1, 1, 276480, 2], [1, 1, 276481, 2], [1, 1, 442368, 2], [1, 1, 442369, 2], [1, 1, 552960, 2], [1, 1, 884736, 2]]]

**level_1:**
  - `grid.value_range`  <- [grid.dtype]  (built-in: IMPL-RANGE)
  - `tiling.ub_factor`  <- [grid.dtype, platform.resources]  (@solves: tile_capacity)
  - `tiling.total`  <- [grid.shape]  (@solves: total_elements)

**level_2:**
  - `tiling.per_core`  <- [tiling.total, platform.resources]  (@solves: per_core)

**level_3:**
  - `tiling.used_cores`  <- [tiling.total, tiling.per_core, platform.resources]  (@solves: used_cores)
  - `tiling.max_core_len`  <- [tiling.total, tiling.per_core]  (@solves: min)

**level_4:**
  - `tiling.last_core_len`  <- [tiling.total, tiling.per_core, tiling.used_cores]  (@solves: last_core_len)
  - `tiling.max_core_tiles`  <- [tiling.max_core_len, tiling.ub_factor]  (@solves: ceil_div)
  - `tiling.max_core_remainder`  <- [tiling.max_core_len, tiling.ub_factor]  (@solves: mod)

**level_5:**
  - `tiling.last_core_tiles`  <- [tiling.last_core_len, tiling.ub_factor]  (@solves: ceil_div)
  - `tiling.last_core_remainder`  <- [tiling.last_core_len, tiling.ub_factor]  (@solves: mod)

## Factor Coverage

- Total factors: 14 (including 0 intermediate)
- Anchor factors: 3
- Explicit constraint coverage: 10
- Built-in derivation coverage: 1
- Uncovered factors: 0
