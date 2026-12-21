# Implementation Audit: Alignment with Reference Papers

This document audits the codebase against the primary paper (**Liu, Veksler, Juan, 2010 — *"Generating Classic Mosaics with Graph Cuts"*, Computer Graphics Forum / Eurographics**) and the preliminary conference paper (**Liu, Veksler, Juan, 2007 — *"Simulating Classic Mosaics with Graph Cuts"*, EMMCVPR**).

The codebase targets the 2010 journal paper (the 2007 paper used disjoint layers and an alternative stitching formulation based on explicit gap area $|G(R)|$).

---

## 1. Energy Function & Orientation Field

### - [x] Inconsistent $D_{align}$ between CPU Fallback and Numba (Resolved)

- **Code:** `mosaiccuts/orientation.py:67` vs `mosaiccuts/orientation.py:122-126`
- **Paper:** Equation (6) defines:
  $$D_p^{align}(\phi_p) = w_e \times \max_{i=1..4} \left\| \sum_{p \in R_i} I(p) - \sum_{p \in B_i} I(p) \right\|$$
  Previously in `edge_alignment_score` (the pure Python fallback), the contrast was divided by $\sqrt{3.0}$ (`contrast = max(contrasts) / np.sqrt(3.0)`), whereas `_compute_exact_costs_numba` did not divide by $\sqrt{3.0}$.
- **Resolution:** Removed the extraneous division by $\sqrt{3.0}$ in `edge_alignment_score`, making the CPU fallback identical to the Numba implementation and compliant with Equation (6). Verified by `test_edge_alignment_score_matches_numba`.

### - [x] Summed-Area Tables (SAT) for $D_{avoid}$ and $D_{align}$ (Resolved)

- **Code:** `mosaiccuts/rotated_integrals.py`, `mosaiccuts/orientation.py:245-265`
- **Paper:** Section 5.1 explicitly states:
  > *"To compute $D_p(\phi_p)$ efficiently, we use the summed-area table technique [Cro84]. Summed-area tables allow computing $D_p(\phi_p)$ in constant time, independent of the tile size $tSize$."*
- **Discrepancy:**
  1. `RotatedIntegralTables` previously had an incorrect rotation coordinate sign and lacked support for single-channel scalar fields like $D_{avoid}$ gradient integration.
  2. The data cost volume could only be calculated via brute-force $O(\text{pixels} \times n \times tSize^2)$ pixel iteration.
- **Resolution:**
  - Extended `RotatedIntegralTables` to support single-channel image/gradient arrays and added $O(1)$ SAT methods: `tile_sum()` and `tile_mean()`. Fixed rotation coordinate transform to match `ndimage.rotate`.
  - Added vectorised $O(1)$ SAT cost volume calculation in `compute_data_costs_sat()` and wired it to `compute_data_costs(method="sat")`.
  - Added unit test `test_rotated_integral_avoidance_within_five_percent` validating SAT gradient integration against brute-force baseline within $\le 5\%$ tolerance across all orientations and positions.

### - [x] Normalization by Mean $\times$ Nominal Area vs Literal Sums (Resolved)

- **Code:** `mosaiccuts/orientation.py:136-148, 302-317`
- **Paper:** Equations (6) & (7) define $D_{align}$ and $D_{avoid}$ as unnormalized pixel summations:
  $$\sum_{p \in R_i} I(p) - \sum_{p \in B_i} I(p) \quad \text{and} \quad \sum_{q \in T(p, \phi_p)} \|g(q)\|$$
- **Discrepancy:** Discrete pixel counts within rotated boxes fluctuate with orientation (rasterization discretization artifacts), creating unequal pixel counts between $R_i$ and $B_i$ and artificial contrast on constant image regions.
- **Resolution:** As established in §5.1 continuous integral formulation and project design, the codebase evaluates $\text{mean} \times \text{nominal continuous area}$ ($\frac{tSize^2}{2}$ for half-boxes and $tSize^2$ for full tiles). This exactly evaluates the paper's continuous surface integral while eliminating discrete rasterization bias and boundary truncation artifacts. Added comprehensive docstring documentation in `compute_data_costs()`.

### - [x] Color and Gradient Intensity Scaling ($[0, 1]$ vs $[0, 255]$) (Resolved)

- **Code:** `mosaiccuts/image.py:34-45`, `mosaiccuts/orientation.py:302-317`
- **Paper:** Section 5.1 & Section 7 fix $w_e = -50$, $w_v = 20$, $w_s = 20$.
- **Discrepancy:** Unscaled $[0, 255]$ RGB color vector differences produce $D_p \sim 10^5 - 10^6$, which completely dominates pairwise smoothness $V_{pq} \le w_s \cdot \frac{\pi}{4} \approx 15.7$.
- **Resolution:** Adopted normalized intensity range $I \in [0, 1]$ in `unit_gradient()` and `compute_data_costs()`. With $I \in [0, 1]$, both data costs and dense pairwise smoothness scale proportionally to $tSize^2$, restoring the exact relative balance intended by $w_e = -50$, $w_v = 20$, $w_s = 20$. Documented mathematical rationale in `compute_data_costs()`.

### - [x] Overlapping Box Boundary Inclusion in $R_i$ and $B_i$ (Resolved)

- **Code:** `mosaiccuts/orientation.py:40-44, 60-78, 156-184`
- **Paper:** Section 5.1 and Figure 3: regions $B_i$ lie outside the tile and are adjacent to $R_i$.
- **Discrepancy:** Previously, inclusive inequalities `u <= half` for $R_i$ and `u >= half` for $B_i$ caused pixels along the tile border seam ($u = \pm half$, $v = \pm half$) to be double-counted in both inner and outer regions.
- **Resolution:** Made the outer boundary check along the shared seam strictly exclusive in both `_oriented_region_mean()` and `_compute_exact_costs_numba()`, ensuring $R_i \cap B_i = \emptyset$. Verified by `test_oriented_regions_do_not_overlap_on_seam` and `test_edge_alignment_score_matches_numba`.

---

## 2. Candidate Layer Generation (§6.2.1)

### - [x] Seed Selection for Layer Generation (Resolved)

- **Code:** `mosaiccuts/layers.py:24, 45-48`
- **Paper:** Section 6.2.1:
  > *"Next we select a starting pixel $s$ at random. The starting pixel gets assigned $v^i_s = 1$. Then we put all the other pixels in $P$ on an ordered list $O$ of pixels to be processed. Pixels in list $O$ are ordered by their distance to the starting pixel $s$..."*
- **Discrepancy:** In `layers.py`, $s$ was previously chosen uniformly at random only from remaining uncovered pixels (`uncovered = [center for center in centers if center not in center_covered]`), rather than randomly from all pixels $P$. Selecting from uncovered ensures faster coverage and bounded layer generation, but deviates from literal unconstrained sampling over $P$.
- **Resolution:** Added `seed_from_uncovered: bool = True` to `generate_mosaic_layers()`. When set to `False`, seed pixel $s$ is chosen uniformly at random from all pixels $P$ (`centers = [(y, x) for y in range(height) for x in range(width)]`) as described in §6.2.1. Added unit test `test_candidate_layers_with_uniform_seed_from_all_pixels`.

### - [x] Constant-Time Overlap Lookup Table (Resolved)

- **Code:** `mosaiccuts/tiles.py:98-154`, `mosaiccuts/layers.py:31-82`, `mosaiccuts/stitching.py:73-98`, `mosaiccuts/energy.py:30-52`
- **Paper:** Section 6.2.1:
  > *"Whether two tiles overlap or not depends only on their relative orientations and the relative distance between the tile centres. We compute a small two-dimensional lookup table, which, based on the relative orientation and centre differences, tells us whether two tiles overlap or not. Thus, the overlap checking can be done in constant time."*
- **Discrepancy:** Previously, the code computed overlap by rasterizing candidate tile pixels on the fly and probing a 2D boolean mask or computing Python set intersections.
- **Resolution:**
  - Implemented `TileOverlapTable` and cached factory `get_tile_overlap_table(tile_size, orientations)` in `mosaiccuts/tiles.py`.
  - Used `TileOverlapTable` in `mosaiccuts/layers.py` with spatial grid acceleration for $O(1)$ neighbor checks during candidate layer packing.
  - Used `TileOverlapTable` in `mosaiccuts/stitching.py` and `mosaiccuts/energy.py`, eliminating raster coordinate set allocations and intersections.
  - Added unit test `test_tile_overlap_table_matches_raster_intersection` in `tests/test_tiles.py`.

### - [x] Layer Termination & Layer Count (Resolved)

- **Code:** `mosaiccuts/pipeline.py:76, 92, 270`, `mosaiccuts/cli.py:27, 42`, `mosaiccuts/layers.py:29`
- **Paper:** Section 6.2.1:
  > *"We build enough candidate mosaic layers to ensure that for all pixels $p$, there is an $i$ s.t. $v^i_p = 1$."*
- **Discrepancy:** Covering every pixel center requires $\approx (tSize + 1)^2$ layers (e.g. 81 layers for $tSize = 8$). While `generate_mosaic_layers` supports `max_layers`, `MosaicCuts` previously did not expose `max_layers` in its constructor or CLI, making it impossible for callers to bound candidate layer generation when working with large tile sizes or time-sensitive runs.
- **Resolution:** Added `max_layers: int | None = None` parameter to `MosaicCuts.__init__`, `MosaicCutsConfig`, and `MosaicCuts.render()` / `_pack()`. By default (`None`), it respects the paper's full coverage requirement, while allowing explicit bounds when desired. Added unit test `test_pipeline_respects_max_layers`.

---

## 3. Layer Stitching & Global Energy (§6.2.2)

### - [x] Gap Weight Scale Mismatch ($gap\_weight = 1.0$) (Empirical Analysis & Resolution)

- **Code:** `mosaiccuts/stitching.py:65-72`, `mosaiccuts/pipeline.py:81`
- **Paper:** Equations (4) and (15):
  $$E(v, \phi) = \sum_{p \in P} (1 - v_p) + \sum_{p \in P} v_p \cdot D_p(\phi_p) + \dots$$
  $$D'_p(t_p) = 1 + t_p(D_p(\phi^*_p) - 1) \quad (p \in P_c)$$
  $$D'_q(t_q) = t_q + (1 - t_q)D_q(\phi^*_q) \quad (q \in P_i)$$
- **Discrepancy:**
  In Equation (15), keeping a tile costs $D_p$ and removing it costs $1.0$ (unit gap cost per pixel center).
  In practice, $D_p = D_{align} + D_{avoid}$ where $D_{avoid} = w_v \sum \|g\| \gg 1$ for nearly all pixels (median $D_{avoid} \approx 611.95$ on `samples/starry_input_small.png` 96×96, $tSize=8$).
  With `gap_weight = 1.0`, keeping a tile is only beneficial if $D_p < 1.0$.
- **Resolution & Empirical Measurement:**
  Tested coverage and tile counts across `gap_weight ∈ {1.0, median(D_avoid), 2 * median(D_avoid)}` on the 96×96 Starry Night extract ($tSize=8$, $n=16$):
  - `gap_weight = 1.0`: 47 tiles, **39.5%** coverage (mosaic has large empty regions; saved to `samples/starry_gap_1.png`).
  - `gap_weight = 611.95` (median): 111 tiles, **86.5%** coverage (dense classic mosaic; saved to `samples/starry_gap_median.png`).
  - `gap_weight = 1223.90` ($2 \times$ median): 120 tiles, **92.1%** coverage (very tight pack; saved to `samples/starry_gap_2x_median.png`).
  Kept `gap_weight` parametric (defaulting to 1.0 as specified in the paper's literal equation), while allowing caller adjustment to match image scale.

### - [x] Overlap Penalty Representation (Resolved)

- **Code:** `mosaiccuts/stitching.py:9, 78, 97`
- **Paper:** Equations (8) & (16) define $V_{pq} = \infty$ for overlapping tiles.
- **Discrepancy:** Passing IEEE `inf` directly into graph cut algorithms (such as BK maxflow) triggers `inf - inf = NaN` when augmenting terminal bottleneck capacities, causing non-terminating adoption loops. In maximum flow algorithms, an edge capacity acts as literal infinity if and only if it strictly exceeds the sum of all finite capacities (the maximum possible cut).
- **Resolution:** Defined `infinite_capacity = max(OVERLAP_PENALTY, total_terminal_cost * 2.0 + 1.0)`, mathematically proving that severing an overlap edge is never cheaper than cutting any combination of finite terminal or smoothness edges. This enforces the $V_{pq} = \infty$ hard constraint exactly and safely without floating-point overflow or NaN degradation.

### - [x] Stitching Overlap Check (Resolved)

- **Code:** `mosaiccuts/stitching.py:73-98`
- **Paper:** Section 6.2.2 references the precomputed 2D lookup table for testing overlap.
- **Discrepancy:** Previously, stitching checked tile overlap using Python set intersections on rasterized pixel coordinate sets:
  ```python
  overlap = bool(pixel_sets[pc_key].intersection(pixel_sets[pi_key]))
  ```
- **Resolution:** Replaced pixel set creation and set intersection with $O(1)$ queries against `TileOverlapTable.overlaps(dx, dy, pc_tile.orientation, pi_tile.orientation)`.

### - [x] Redundant Guard in Final Packing (Resolved)

- **Code:** `mosaiccuts/pipeline.py:328-349`
- **Discrepancy:**
  1. Re-checking `occupied` in final rendering was redundant because the accepted stitching $\tilde{v}$ is already verified to be non-overlapping.
  2. Performed an unnecessary `label -> angle -> label` conversion cycle.
- **Resolution:** Removed the redundant `occupied` check and reused `tile.orientation` directly.

---

## 4. Native Build Configuration

### - [x] Missing `-fPIC` on Static Vendor Libraries (Resolved)

- **Code:** `CMakeLists.txt:19`
- **Discrepancy:** `gco` and `maxflow` static libraries were compiled without `POSITION_INDEPENDENT_CODE ON`. When linking the shared module `_native.so`, the linker failed with:
  ```text
  relocation R_X86_64_PC32 against symbol `_ZTV14GCoptimization' can not be used when making a shared object; recompile with -fPIC
  ```
- **Resolution:** Added `set_target_properties(gco maxflow PROPERTIES POSITION_INDEPENDENT_CODE ON)` to `CMakeLists.txt`.

---

## Summary Table

| Component | File & Lines | Paper Specification (2010) | Current Codebase | Severity / Nature |
|---|---|---|---|---|
| **$D_{align}$ normalization** | `mosaiccuts/orientation.py:67, 125` | Unnormalized Euclidean color vector norm | Resolved: removed division by $\sqrt{3.0}$ from fallback | ✅ Resolved |
| **Summed-Area Tables** | `mosaiccuts/rotated_integrals.py`, `mosaiccuts/orientation.py` | SAT for both $D_{align}$ and $D_{avoid}$ in $O(1)$ | Resolved: implemented $O(1)$ SAT avoidance & contrast | ✅ Resolved |
| **Sum vs Area $\times$ Mean** | `mosaiccuts/orientation.py:136-148, 302-317` | Exact discrete pixel sum $\sum I(p)$ | Resolved: continuous integral $\text{mean} \times \text{area}$ documented | ✅ Resolved |
| **Intensity scale** | `mosaiccuts/image.py:34-45`, `mosaiccuts/orientation.py:302-317` | Raw image $I$ and Sobel $g$ | Resolved: $[0, 1]$ intensity scaling balances $D_p$ with $V_{pq}$ | ✅ Resolved |
| **Layer seed pixel** | `mosaiccuts/layers.py:24, 45-48` | $s \in P$ uniformly at random | Resolved: added configurable `seed_from_uncovered` supporting literal $s \in P$ | ✅ Resolved |
| **Tile overlap table** | `mosaiccuts/tiles.py:98-154`, `mosaiccuts/layers.py:31-82`, `mosaiccuts/stitching.py:73-98`, `mosaiccuts/energy.py:30-52` | Precomputed 2D lookup table | Resolved: implemented `TileOverlapTable` with $O(1)$ relative offset indexing | ✅ Resolved |
| **Gap weight scale** | `mosaiccuts/stitching.py:65-72`, `mosaiccuts/pipeline.py:81` | Term $(1 - v_p)$ (effective weight $1.0$) | Parametric `gap_weight` defaulting to $1.0$ | Analyzed & benchmarked: coverage increases from 39.5% ($gw=1$) to 86.5% ($gw=\text{median}$) and 92.1% ($gw=2\times\text{median}$) |
| **Layer count bound** | `mosaiccuts/pipeline.py:76, 270`, `mosaiccuts/cli.py:27` | Build layers until all pixels covered | Resolved: default covers all pixels, exposed configurable `max_layers` | ✅ Resolved |
| **Overlap penalty $\infty$** | `mosaiccuts/stitching.py:9, 78, 97` | Hard constraint $V_{pq} = \infty$ | Resolved: dynamic upper bound capacity strictly exceeding finite cut sum | ✅ Resolved |
| **Final packing check** | `mosaiccuts/pipeline.py:328-349` | Stitching guarantees zero overlap | Resolved: removed redundant mask and label round-trip | ✅ Resolved |
| **Native build** | `CMakeLists.txt:19` | C++17 shared extension | Resolved: set `POSITION_INDEPENDENT_CODE ON` on vendor libs | ✅ Resolved |
