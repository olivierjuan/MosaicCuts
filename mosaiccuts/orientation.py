from typing import Literal

import numpy as np
try:
    from numba import njit
except ImportError:
    njit = None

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
    # Farthest corner of the region: the window must contain it at any angle.
    radius = int(np.ceil(np.hypot(
        max(abs(u0), abs(u1)), max(abs(v0), abs(v1))
    ))) + 1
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
    thickness = tile_size / 2.0
    regions = (
        (
            (0.0, half, -half, half),
            (half, half + thickness, -half, half),
            (True, False, False, False),
        ),
        (
            (-half, 0.0, -half, half),
            (-half - thickness, -half, -half, half),
            (False, True, False, False),
        ),
        (
            (-half, half, 0.0, half),
            (-half, half, half, half + thickness),
            (False, False, True, False),
        ),
        (
            (-half, half, -half, 0.0),
            (-half, half, -half - thickness, -half),
            (False, False, False, True),
        ),
    )
    contrasts = []
    for inner, outer, strict in regions:
        inner_mean = _oriented_region_mean(
            image, center_x, center_y, angle, *inner
        )
        outer_mean = _oriented_region_mean(
            image, center_x, center_y, angle, *outer, *strict
        )
        if inner_mean is None or outer_mean is None:
            continue
        contrasts.append(
            float(np.linalg.norm(inner_mean - outer_mean)) / 255.0
        )
    if not contrasts:
        return 0.0
    contrast = max(contrasts)
    return contrast * (tile_size * tile_size / 2.0)


if njit is not None:
    @njit(cache=True)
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
        half = tile_size / 2.0
        reach = tile_size / 2.0 + half  # outer side of the B regions
        # The farthest corner of a B region is at (reach, half). A smaller
        # window would truncate B by an amount that depends on the angle.
        radius = int(np.ceil(np.sqrt(reach * reach + half * half))) + 1
        cosines = np.cos(labels)
        sines = np.sin(labels)
        inner_sum = np.empty((4, 3), dtype=np.float64)
        outer_sum = np.empty((4, 3), dtype=np.float64)
        inner_count = np.empty(4, dtype=np.int64)
        outer_count = np.empty(4, dtype=np.int64)

        for y in range(height):
            y0 = max(0, y - radius)
            y1 = min(height, y + radius + 1)
            for x in range(width):
                x0 = max(0, x - radius)
                x1 = min(width, x + radius + 1)
                for label_index in range(num_labels):
                    cos = cosines[label_index]
                    sin = sines[label_index]
                    inner_sum[:] = 0.0
                    outer_sum[:] = 0.0
                    inner_count[:] = 0
                    outer_count[:] = 0
                    gradient_sum = 0.0
                    gradient_count = 0

                    for py in range(y0, y1):
                        dy = py - y
                        for px in range(x0, x1):
                            dx = px - x
                            u = dx * cos + dy * sin
                            v = dy * cos - dx * sin
                            in_u = abs(u) <= half
                            in_v = abs(v) <= half
                            if in_u and in_v:
                                gradient_sum += gradient[py, px]
                                gradient_count += 1
                                # Half tiles R_i (sides +u, -u, +v, -v).
                                for side in range(4):
                                    if (
                                        (side == 0 and u >= 0.0)
                                        or (side == 1 and u <= 0.0)
                                        or (side == 2 and v >= 0.0)
                                        or (side == 3 and v <= 0.0)
                                    ):
                                        inner_count[side] += 1
                                        for channel in range(3):
                                            inner_sum[side, channel] += (
                                                image[py, px, channel]
                                            )
                                continue
                            # Bands B_i, adjacent to R_i outside the tile.
                            if in_v and abs(u) <= reach:
                                side = 0 if u > 0.0 else 1
                            elif in_u and abs(v) <= reach:
                                side = 2 if v > 0.0 else 3
                            else:
                                continue
                            outer_count[side] += 1
                            for channel in range(3):
                                outer_sum[side, channel] += image[py, px, channel]

                    maximum_contrast = 0.0
                    for side in range(4):
                        if inner_count[side] == 0 or outer_count[side] == 0:
                            continue
                        contrast = 0.0
                        for channel in range(3):
                            difference = (
                                inner_sum[side, channel] / inner_count[side]
                                - outer_sum[side, channel] / outer_count[side]
                            ) / 255.0
                            contrast += difference * difference
                        maximum_contrast = max(
                            maximum_contrast, np.sqrt(contrast)
                        )

                    unary[y, x, label_index] = np.float32(
                        alignment_weight
                        * maximum_contrast
                        * (tile_size * tile_size / 2.0)
                        + avoidance_weight
                        * (
                            gradient_sum / gradient_count
                            if gradient_count > 0
                            else 0.0
                        )
                        * (tile_size * tile_size)
                    )
        return unary


def modular_angle_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    delta = np.abs(a[..., None] - b[None, ...])
    return np.minimum(delta, np.pi / 2.0 - delta)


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


def build_orientation_neighbors(
    height: int,
    width: int,
    tile_size: int,
) -> np.ndarray:
    """Build dense Euclidean disk orientation neighborhood dist <= sqrt(2)*tSize (§5.2)."""
    offsets = get_orientation_paper_offsets(tile_size)
    return _build_neighbor_pairs_from_offsets(height, width, offsets)


def build_orientation_neighbors_sparse(
    height: int,
    width: int,
    tile_size: int,
    directions: int = 16,
    radii: list[int] | None = None,
) -> np.ndarray:
    """Build sparse orientation neighborhood in ring [tSize, sqrt(2)*tSize] (REVIEWS.md:T9)."""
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
    - Intensity scaling [0, 1]: The paper specifies weights we = -50, wv = 20,
      ws = 20. When raw [0, 255] values are summed over a tile, data costs reach
      10^5 - 10^6, overwhelming pairwise smoothness (max ws * pi/4 ≈ 15.7).
      Computing data costs with intensities scaled to [0, 1] (and corresponding
      unit Sobel gradient) scales D_p proportionally to tSize^2, preserving
      exact balance with pairwise smoothness.
    - Mean × Nominal Area: Unnormalized pixel summations in rotated boxes suffer
      from rasterization discretization artifacts (unequal pixel counts between
      R_i and B_i causing spurious contrast on flat fields, and truncated counts
      at boundaries). Multiplying region means by nominal continuous area
      (tSize^2 / 2 for R_i/B_i and tSize^2 for tile avoidance) evaluates the
      continuous integral of Equations (6) and (7) without discretization bias.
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
                gradient_mean = gradient_sum / py.size if py.size else 0.0
                unary[y, x, label] = np.float32(
                    alignment_weight * alignment
                    + avoidance_weight
                    * gradient_mean
                    * (tile_size * tile_size)
                )
    return unary


def build_orientation_field(
    image: np.ndarray,
    gradient: np.ndarray,
    tile_size: int,
    orientations: int = 32,
    alignment_weight: float = -50.0,
    avoidance_weight: float = 20.0,
    smoothness_weight: float = 1.0,
    iterations: int = 5,
    callback=None,
    capture_callback=None,
    data_costs: np.ndarray | None = None,
    orientation_neighborhood: Literal["paper", "ring", "grid"] = "ring",
) -> np.ndarray:
    """Compute the optimal orientation field phi* using alpha-expansion (§6.1).

    Parameters:
    - orientation_neighborhood: "ring" uses a sparse ring neighborhood subsampled
      along directions within [tSize, sqrt(2)*tSize] with pairwise costs scaled
      by n_paper / n_ring to preserve total smoothness weight per pixel.
      "paper" uses the dense Euclidean disk neighborhood dist <= sqrt(2)*tSize (§5.2).
      "grid" uses the 4-connected grid of the authors' original C++ code, with
      pairwise costs scaled by sum(|dx|) over the paper offsets, so that a
      slowly varying field pays about the same total. 10 to 20 times faster.
    - smoothness_weight: ws. The paper uses 20 but does not give its intensity
      range. With intensities in [0, 1], ws = 20 makes the smoothing dominate
      and the field collapses to a single label; with [0, 255] (ws = 20/255
      here) neighbouring tiles are nearly independent. ws = 1 was chosen by
      measurement between the two (see REVIEWS.md, T11).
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
            height,
            width,
            tile_size,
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
            height,
            width,
            [(0, 1), (1, 0)],
        )
    else:
        pairwise = build_pairwise_costs(
            orientations,
            smoothness_weight,
        )
        neighbor_array = build_orientation_neighbors(
            height,
            width,
            tile_size,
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
