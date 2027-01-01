from typing import Literal

import numpy as np
from ._jit import njit, prange

from . import _native


def _oriented_region_mean(
    image: np.ndarray,
    center_x: int,
    center_y: int,
    angle: float,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    strict_u0: bool = False,
    strict_u1: bool = False,
    strict_v0: bool = False,
    strict_v1: bool = False,
) -> np.ndarray | None:
    """Mean colour of a rotated box, or None if it misses the image."""
    height, width = image.shape[:2]
    # The rotated rectangle reaches its farthest corner, not max(|u|, |v|).
    radius = int(np.ceil(np.hypot(
        max(abs(u0), abs(u1)), max(abs(v0), abs(v1))
    ))) + 2
    y_start = max(0, center_y - radius)
    y_stop = min(height, center_y + radius + 1)
    x_start = max(0, center_x - radius)
    x_stop = min(width, center_x + radius + 1)

    ys = np.arange(y_start, y_stop)
    xs = np.arange(x_start, x_stop)
    dy = ys[:, None] - center_y
    dx = xs[None, :] - center_x
    cos = float(np.cos(angle))
    sin = float(np.sin(angle))
    u = dx * cos + dy * sin
    v = dy * cos - dx * sin
    u_cond = (u > u0) if strict_u0 else (u >= u0)
    u_cond &= (u < u1) if strict_u1 else (u <= u1)
    v_cond = (v > v0) if strict_v0 else (v >= v0)
    v_cond &= (v < v1) if strict_v1 else (v <= v1)
    mask = u_cond & v_cond
    if not np.any(mask):
        return None
    return image[y_start:y_stop, x_start:x_stop][mask].mean(axis=0)


def edge_alignment_score(
    image: np.ndarray,
    center_x: int,
    center_y: int,
    angle: float,
    tile_size: int,
) -> float:
    half = tile_size / 2.0
    # Figure 3 (both papers): B_i is a tSize x tSize/2 strip outside side
    # i, the mirror of R_i, so |R_i| = |B_i| = tSize^2/2.
    thickness = half
    # Half-open partition: inner [lo, hi), outer [hi, hi + thickness) on
    # the shared seam, so R_i and B_i are disjoint and tile the half.
    regions = (
        (
            (0.0, half, -half, half),
            (half, half + thickness, -half, half),
            (False, True, False, True),
            (False, True, False, True),
        ),
        (
            (-half, 0.0, -half, half),
            (-half - thickness, -half, -half, half),
            (False, True, False, True),
            (False, True, False, True),
        ),
        (
            (-half, half, 0.0, half),
            (-half, half, half, half + thickness),
            (False, True, False, True),
            (False, True, False, True),
        ),
        (
            (-half, half, -half, 0.0),
            (-half, half, -half - thickness, -half),
            (False, True, False, True),
            (False, True, False, True),
        ),
    )
    contrasts = []
    for inner, outer, inner_strict, outer_strict in regions:
        inner_mean = _oriented_region_mean(
            image, center_x, center_y, angle, *inner, *inner_strict
        )
        outer_mean = _oriented_region_mean(
            image, center_x, center_y, angle, *outer, *outer_strict
        )
        if inner_mean is None or outer_mean is None:
            # Region entirely outside the image: no evidence for this
            # side. Skip it, as _compute_exact_costs_numba does, instead
            # of fabricating a contrast against a black zero-fill.
            continue
        contrasts.append(
            float(np.linalg.norm(inner_mean / 255.0 - outer_mean / 255.0))
        )
    if not contrasts:
        return 0.0
    contrast = max(contrasts)
    return contrast * (tile_size * tile_size / 2.0)


def modular_angle_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    delta = np.abs(a[..., None] - b[None, ...])
    return np.minimum(delta, np.pi / 2.0 - delta)


if njit is not None:
    @njit(cache=True)
    def _cost_regions(labels: np.ndarray, tile_size: int):
        """Pixel offsets of R_i, B_i (i = 0..3) and T per label (Eq. 6/7).

        Offsets are listed in row-major order, so the kernel sums them
        in the same order as a scan of the window around the centre.
        """
        num_labels = labels.shape[0]
        half = tile_size / 2.0
        thickness = half
        # Farthest corner of an outer strip: (tSize, tSize/2) in (u, v).
        radius = int(np.ceil(np.sqrt(1.25) * tile_size)) + 2
        capacity = (2 * radius + 1) * (2 * radius + 1)
        u0_values = (0.0, -half, -half, -half)
        u1_values = (half, 0.0, half, half)
        v0_values = (-half, -half, 0.0, -half)
        v1_values = (half, half, half, 0.0)
        outer_u0 = (half, -half - thickness, -half, -half)
        outer_u1 = (half + thickness, -half, half, half)
        outer_v0 = (-half, -half, half, -half - thickness)
        outer_v1 = (half, half, half + thickness, -half)

        inner = np.zeros((num_labels, 4, capacity, 2), dtype=np.int64)
        inner_count = np.zeros((num_labels, 4), dtype=np.int64)
        outer = np.zeros((num_labels, 4, capacity, 2), dtype=np.int64)
        outer_count = np.zeros((num_labels, 4), dtype=np.int64)
        tile = np.zeros((num_labels, capacity, 2), dtype=np.int64)
        tile_count = np.zeros(num_labels, dtype=np.int64)
        for label_index in range(num_labels):
            cos = np.cos(labels[label_index])
            sin = np.sin(labels[label_index])
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    u = dx * cos + dy * sin
                    v = dy * cos - dx * sin
                    for side in range(4):
                        if (
                            u >= u0_values[side]
                            and u < u1_values[side]
                            and v >= v0_values[side]
                            and v < v1_values[side]
                        ):
                            k = inner_count[label_index, side]
                            inner[label_index, side, k, 0] = dy
                            inner[label_index, side, k, 1] = dx
                            inner_count[label_index, side] = k + 1
                        if (
                            u >= outer_u0[side]
                            and u < outer_u1[side]
                            and v >= outer_v0[side]
                            and v < outer_v1[side]
                        ):
                            k = outer_count[label_index, side]
                            outer[label_index, side, k, 0] = dy
                            outer[label_index, side, k, 1] = dx
                            outer_count[label_index, side] = k + 1
                    if -half <= u < half and -half <= v < half:
                        k = tile_count[label_index]
                        tile[label_index, k, 0] = dy
                        tile[label_index, k, 1] = dx
                        tile_count[label_index] = k + 1
        return inner, inner_count, outer, outer_count, tile, tile_count

    @njit(cache=True)
    def _region_sum(image, y, x, offsets, count):
        height = image.shape[0]
        width = image.shape[1]
        red = 0.0
        green = 0.0
        blue = 0.0
        pixels = 0
        for k in range(count):
            py = y + offsets[k, 0]
            px = x + offsets[k, 1]
            if 0 <= py < height and 0 <= px < width:
                pixels += 1
                red += image[py, px, 0]
                green += image[py, px, 1]
                blue += image[py, px, 2]
        return red, green, blue, pixels

    @njit(cache=True, parallel=True)
    def _compute_exact_costs_numba(
        image: np.ndarray,
        gradient: np.ndarray,
        labels: np.ndarray,
        tile_size: int,
        alignment_weight: float,
        avoidance_weight: float,
    ) -> np.ndarray:
        height = image.shape[0]
        width = image.shape[1]
        num_labels = labels.shape[0]
        unary = np.empty((height, width, num_labels), dtype=np.float32)
        inner, inner_count, outer, outer_count, tile, tile_count = (
            _cost_regions(labels, tile_size)
        )

        for y in prange(height):
            for x in range(width):
                for label_index in range(num_labels):
                    maximum_contrast = 0.0
                    for side in range(4):
                        ir, ig, ib, icount = _region_sum(
                            image, y, x, inner[label_index, side],
                            inner_count[label_index, side],
                        )
                        orr, og, ob, ocount = _region_sum(
                            image, y, x, outer[label_index, side],
                            outer_count[label_index, side],
                        )
                        if icount > 0 and ocount > 0:
                            dr = (ir / icount - orr / ocount) / 255.0
                            dg = (ig / icount - og / ocount) / 255.0
                            db = (ib / icount - ob / ocount) / 255.0
                            contrast = np.sqrt(dr * dr + dg * dg + db * db)
                            if contrast > maximum_contrast:
                                maximum_contrast = contrast

                    gradient_sum = 0.0
                    offsets = tile[label_index]
                    for k in range(tile_count[label_index]):
                        py = y + offsets[k, 0]
                        px = x + offsets[k, 1]
                        if 0 <= py < height and 0 <= px < width:
                            gradient_sum += gradient[py, px]

                    unary[y, x, label_index] = np.float32(
                        alignment_weight
                        * maximum_contrast
                        * (tile_size * tile_size / 2.0)
                        + avoidance_weight * gradient_sum
                    )
        return unary


def build_pairwise_costs(
    orientations: int,
    smoothness_weight: float,
) -> np.ndarray:
    pairwise = np.zeros(
        (orientations, orientations),
        dtype=np.float32,
    )
    for i in range(orientations):
        for j in range(orientations):
            delta = abs(i - j) * np.pi / (2.0 * orientations)
            circular = min(delta, np.pi / 2.0 - delta)
            pairwise[i, j] = smoothness_weight * circular
    return pairwise


def get_orientation_paper_offsets(tile_size: int) -> list[tuple[int, int]]:
    threshold = np.sqrt(2.0) * tile_size
    radius = int(np.floor(threshold))
    offsets: list[tuple[int, int]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            distance_squared = dy * dy + dx * dx
            if distance_squared == 0 or distance_squared > threshold * threshold:
                continue
            if dy > 0 or (dy == 0 and dx > 0):
                offsets.append((dy, dx))
    return offsets


def get_orientation_ring_offsets(
    tile_size: int,
    directions: int = 16,
    radii: list[int] | None = None,
) -> list[tuple[int, int]]:
    if radii is None:
        radii = [int(round(0.5 * (1.0 + np.sqrt(2.0)) * tile_size))]

    threshold_min = float(tile_size)
    threshold_max = np.sqrt(2.0) * tile_size

    unique_offsets: set[tuple[int, int]] = set()
    for r in radii:
        for k in range(directions):
            theta = k * np.pi / directions
            dy = int(round(r * np.sin(theta)))
            dx = int(round(r * np.cos(theta)))
            if dy == 0 and dx == 0:
                continue
            if dy < 0 or (dy == 0 and dx < 0):
                dy, dx = -dy, -dx
            norm = np.hypot(dy, dx)
            if threshold_min <= norm <= threshold_max:
                unique_offsets.add((dy, dx))
    return sorted(unique_offsets)


def _build_neighbor_pairs_from_offsets(
    height: int,
    width: int,
    offsets: list[tuple[int, int]],
) -> np.ndarray:
    pairs: list[np.ndarray] = []
    for dy, dx in offsets:
        y0 = max(0, -dy)
        y1 = min(height, height - dy)
        x0 = max(0, -dx)
        x1 = min(width, width - dx)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        first = yy * width + xx
        second = (yy + dy) * width + (xx + dx)
        pairs.append(np.stack((first.ravel(), second.ravel()), axis=1))

    if not pairs:
        return np.empty((0, 2), dtype=np.int32)
    neighbors = np.concatenate(pairs, axis=0)
    return neighbors[np.lexsort((neighbors[:, 1], neighbors[:, 0]))]


GRID4_OFFSETS = [(0, 1), (1, 0)]


def build_orientation_neighbors(
    height: int,
    width: int,
    tile_size: int,
    neighborhood: Literal["paper", "grid4", "ring", "grid"] = "paper",
) -> np.ndarray:
    """Orientation neighbourhood N as (p, q) pairs, each pair once.

    "paper": Euclidean disk dist <= sqrt(2)*tSize (2010 §5.2).
    "grid4": 4-connected pixel grid, unscaled (paper 2007).
    "grid": 4-connected pixel grid with the T11 smoothness scaling.
    "ring": sparse ring in [tSize, sqrt(2)*tSize].
    """
    if neighborhood == "grid4":
        offsets = GRID4_OFFSETS
    elif neighborhood == "grid":
        offsets = GRID4_OFFSETS
    elif neighborhood == "paper":
        offsets = get_orientation_paper_offsets(tile_size)
    elif neighborhood == "ring":
        offsets = get_orientation_ring_offsets(tile_size)
    else:
        raise ValueError(
            "orientation neighborhood must be 'paper', 'grid4', 'ring' or 'grid'"
        )
    return _build_neighbor_pairs_from_offsets(height, width, offsets)


def build_orientation_neighbors_sparse(
    height: int,
    width: int,
    tile_size: int,
    directions: int = 16,
    radii: list[int] | None = None,
) -> np.ndarray:
    """Build sparse orientation neighborhood in ring [tSize, sqrt(2)*tSize]."""
    offsets = get_orientation_ring_offsets(tile_size, directions, radii)
    return _build_neighbor_pairs_from_offsets(height, width, offsets)


def compute_data_costs(
    image: np.ndarray,
    gradient: np.ndarray,
    tile_size: int,
    orientations: int,
    alignment_weight: float,
    avoidance_weight: float,
    method: str = "numba" if njit is not None else "sat",
) -> np.ndarray:
    """Compute the data cost volume D_p(phi_p) for all pixels and orientations.

    Notes on Paper Alignment (§5.1, Eq. 6 & 7):
    - D_avoid is the literal Eq. (7) sum of Sobel magnitudes over the
      rasterized tile T(p, phi_p) (half-open, see tile_pixels). No mean or
      nominal-area rescaling.
    - D_align is Eq. (6) with R_i the half of the tile next to side i and
      B_i its mirror strip outside the tile (Figure 3), both
      tSize x tSize/2. It is computed as the contrast of region *means*
      scaled by tSize^2/2, which equals the literal sum difference when
      both regions lie in the image and stays unbiased when the image
      border clips one of them. Intensities are scaled to [0, 1] so that
      we = -50, wv = 20, ws = 20 (paper §7) are comparable; on [0, 255]
      data costs would reach 10^5-10^6 and drown the pairwise term.
    """
    if method == "sat":
        from .rotated_integrals import compute_data_costs_sat

        return compute_data_costs_sat(
            image,
            gradient,
            tile_size,
            orientations,
            alignment_weight,
            avoidance_weight,
        )

    height, width = image.shape[:2]
    labels = np.linspace(0.0, np.pi / 2.0, orientations, endpoint=False)
    if njit is not None and method == "numba":
        return _compute_exact_costs_numba(
            image,
            gradient,
            labels,
            tile_size,
            alignment_weight,
            avoidance_weight,
        )

    unary = np.empty((height, width, orientations), dtype=np.float32)
    from .tiles import tile_pixels
    for y in range(height):
        for x in range(width):
            for label, angle in enumerate(labels):
                alignment = edge_alignment_score(
                    image,
                    x,
                    y,
                    float(angle),
                    tile_size,
                )
                py, px = tile_pixels(
                    height,
                    width,
                    x,
                    y,
                    tile_size,
                    float(angle),
                )
                gradient_sum = (
                    float(gradient[py, px].sum()) if py.size else 0.0
                )
                unary[y, x, label] = np.float32(
                    alignment_weight * alignment
                    + avoidance_weight * gradient_sum
                )
    return unary


def build_orientation_field(
    image: np.ndarray,
    gradient: np.ndarray,
    tile_size: int,
    orientations: int = 32,
    alignment_weight: float = -50.0,
    avoidance_weight: float = 20.0,
    smoothness_weight: float = 20.0,
    iterations: int = -1,
    callback=None,
    capture_callback=None,
    data_costs: np.ndarray | None = None,
    orientation_neighborhood: Literal[
        "paper", "grid4", "ring", "grid"
    ] = "grid4",
) -> np.ndarray:
    """Compute the optimal orientation field phi* using alpha-expansion (§6.1).

    Parameters:
    - iterations: alpha-expansion passes; -1 (default) runs until
      convergence, as in the GCO default. The paper does not fix a count.
    - orientation_neighborhood: "grid4" (default) the 4-connected grid
      of the 2007 paper, unscaled; "paper" the dense Euclidean disk
      dist <= sqrt(2)*tSize (2010 §5.2), about pi*tSize^2 neighbours per
      pixel and far slower; "ring" the sparse ring with n_paper/n_ring
      scaling; "grid" the 4-connected grid with T11 scaling.
    """
    height, width = image.shape[:2]
    labels = np.linspace(0.0, np.pi / 2.0, orientations, endpoint=False)

    unary = (
        data_costs
        if data_costs is not None
        else (
            _compute_exact_costs_numba(
                image,
                gradient,
                labels,
                tile_size,
                alignment_weight,
                avoidance_weight,
            )
            if njit is not None
            else compute_data_costs(
                image,
                gradient,
                tile_size,
                orientations,
                alignment_weight,
                avoidance_weight,
            )
        )
    )

    if orientation_neighborhood == "ring":
        paper_offsets = get_orientation_paper_offsets(tile_size)
        ring_offsets = get_orientation_ring_offsets(tile_size)
        scale = len(paper_offsets) / max(1, len(ring_offsets))
        pairwise = build_pairwise_costs(
            orientations,
            smoothness_weight * scale,
        )
        neighbor_array = build_orientation_neighbors_sparse(
            height, width, tile_size
        )
    elif orientation_neighborhood == "grid":
        scale = sum(
            abs(dx) for _, dx in get_orientation_paper_offsets(tile_size)
        )
        pairwise = build_pairwise_costs(
            orientations,
            smoothness_weight * scale,
        )
        neighbor_array = _build_neighbor_pairs_from_offsets(
            height, width, [(0, 1), (1, 0)]
        )
    elif orientation_neighborhood == "grid4":
        pairwise = build_pairwise_costs(orientations, smoothness_weight)
        neighbor_array = build_orientation_neighbors(
            height, width, tile_size, "grid4"
        )
    elif orientation_neighborhood == "paper":
        pairwise = build_pairwise_costs(orientations, smoothness_weight)
        neighbor_array = build_orientation_neighbors(
            height, width, tile_size, "paper"
        )
    else:
        raise ValueError(
            "orientation neighborhood must be 'paper', 'grid4', 'ring' or 'grid'"
        )

    flat_unary = unary.reshape(height * width, orientations)
    if capture_callback is not None:
        labels_result = _native.alpha_expansion_capture(
            flat_unary,
            pairwise,
            neighbor_array,
            iterations,
            capture_callback,
        )
    elif callback is None:
        labels_result = _native.alpha_expansion(
            flat_unary,
            pairwise,
            neighbor_array,
            iterations,
        )
    else:
        labels_result = _native.alpha_expansion_callback(
            flat_unary,
            pairwise,
            neighbor_array,
            iterations,
            callback,
        )
    return labels_result.reshape(height, width)
