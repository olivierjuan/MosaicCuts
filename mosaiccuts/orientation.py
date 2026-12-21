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
) -> np.ndarray:
    height, width = image.shape[:2]
    radius = int(np.ceil(max(abs(u0), abs(u1), abs(v0), abs(v1)))) + 2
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
    mask = (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1)
    if not np.any(mask):
        return np.zeros(3, dtype=np.float64)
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
        ((0.0, half, -half, half), (half, half + thickness, -half, half)),
        ((-half, 0.0, -half, half), (-half - thickness, -half, -half, half)),
        ((-half, half, 0.0, half), (-half, half, half, half + thickness)),
        ((-half, half, -half, 0.0), (-half, half, -half - thickness, -half)),
    )
    contrasts = []
    for inner, outer in regions:
        inner_mean = _oriented_region_mean(
            image, center_x, center_y, angle, *inner
        ) / 255.0
        outer_mean = _oriented_region_mean(
            image, center_x, center_y, angle, *outer
        ) / 255.0
        contrasts.append(float(np.linalg.norm(inner_mean - outer_mean)))
    if not contrasts:
        return 0.0
    contrast = max(contrasts) / np.sqrt(3.0)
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
        thickness = tile_size / 2.0

        for y in range(height):
            for x in range(width):
                for label_index in range(num_labels):
                    angle = labels[label_index]
                    cos = np.cos(angle)
                    sin = np.sin(angle)
                    maximum_contrast = 0.0

                    u0_values = (0.0, -half, -half, -half)
                    u1_values = (half, 0.0, half, half)
                    v0_values = (-half, -half, 0.0, -half)
                    v1_values = (half, half, half, 0.0)
                    outer_u0 = (half, -half - thickness, -half, -half)
                    outer_u1 = (half + thickness, -half, half, half)
                    outer_v0 = (-half, -half, half, -half - thickness)
                    outer_v1 = (half, half, half + thickness, -half)

                    for side in range(4):
                        inner_sum = np.zeros(3, dtype=np.float64)
                        inner_count = 0
                        outer_sum = np.zeros(3, dtype=np.float64)
                        outer_count = 0
                        radius = int(np.ceil(np.sqrt(2.0) * tile_size / 2.0)) + 2
                        y0 = max(0, y - radius)
                        y1 = min(height, y + radius + 1)
                        x0 = max(0, x - radius)
                        x1 = min(width, x + radius + 1)

                        for py in range(y0, y1):
                            dy = py - y
                            for px in range(x0, x1):
                                dx = px - x
                                u = dx * cos + dy * sin
                                v = dy * cos - dx * sin
                                if (
                                    u >= u0_values[side]
                                    and u <= u1_values[side]
                                    and v >= v0_values[side]
                                    and v <= v1_values[side]
                                ):
                                    inner_count += 1
                                    inner_sum[0] += image[py, px, 0]
                                    inner_sum[1] += image[py, px, 1]
                                    inner_sum[2] += image[py, px, 2]
                                if (
                                    u >= outer_u0[side]
                                    and u <= outer_u1[side]
                                    and v >= outer_v0[side]
                                    and v <= outer_v1[side]
                                ):
                                    outer_count += 1
                                    outer_sum[0] += image[py, px, 0]
                                    outer_sum[1] += image[py, px, 1]
                                    outer_sum[2] += image[py, px, 2]

                        if inner_count > 0 and outer_count > 0:
                            contrast = 0.0
                            for channel in range(3):
                                difference = (
                                    inner_sum[channel] / inner_count
                                    - outer_sum[channel] / outer_count
                                ) / 255.0
                                contrast += difference * difference
                            contrast = np.sqrt(contrast)
                            if contrast > maximum_contrast:
                                maximum_contrast = contrast

                    gradient_sum = 0.0
                    gradient_count = 0
                    radius = int(np.ceil(np.sqrt(2.0) * tile_size / 2.0)) + 1
                    y0 = max(0, y - radius)
                    y1 = min(height, y + radius + 1)
                    x0 = max(0, x - radius)
                    x1 = min(width, x + radius + 1)
                    for py in range(y0, y1):
                        dy = py - y
                        for px in range(x0, x1):
                            dx = px - x
                            u = dx * cos + dy * sin
                            v = dy * cos - dx * sin
                            if abs(u) <= half and abs(v) <= half:
                                gradient_sum += gradient[py, px]
                                gradient_count += 1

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


def build_orientation_neighbors(
    height: int,
    width: int,
    tile_size: int,
) -> np.ndarray:
    threshold = np.sqrt(2.0) * tile_size
    radius = int(np.floor(threshold))
    offsets: list[tuple[int, int]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            distance_squared = dy * dy + dx * dx
            if distance_squared == 0:
                continue
            if distance_squared > threshold * threshold:
                continue
            if dy > 0 or (dy == 0 and dx > 0):
                offsets.append((dy, dx))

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


def compute_data_costs(
    image: np.ndarray,
    gradient: np.ndarray,
    tile_size: int,
    orientations: int,
    alignment_weight: float,
    avoidance_weight: float,
) -> np.ndarray:
    height, width = image.shape[:2]
    labels = np.linspace(0.0, np.pi / 2.0, orientations, endpoint=False)
    if njit is not None:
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
    smoothness_weight: float = 20.0,
    iterations: int = 5,
    callback=None,
    capture_callback=None,
    data_costs: np.ndarray | None = None,
) -> np.ndarray:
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
