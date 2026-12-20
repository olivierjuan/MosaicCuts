import numpy as np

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
    thickness = max(2.0, tile_size / 4.0)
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
        )
        outer_mean = _oriented_region_mean(
            image, center_x, center_y, angle, *outer
        )
        contrasts.append(float(np.linalg.norm(inner_mean - outer_mean)))
    if not contrasts:
        return 0.0
    return max(contrasts) / (255.0 * np.sqrt(3.0))


def modular_angle_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    delta = np.abs(a[..., None] - b[None, ...])
    return np.minimum(delta, np.pi / 2.0 - delta)


def build_orientation_field(
    image: np.ndarray,
    gradient: np.ndarray,
    tile_size: int,
    orientations: int = 32,
    alignment_weight: float = -50.0,
    avoidance_weight: float = 20.0,
    smoothness_weight: float = 20.0,
    iterations: int = 5,
) -> np.ndarray:
    height, width = image.shape[:2]
    labels = np.linspace(0.0, np.pi / 2.0, orientations, endpoint=False)
    unary = np.empty((height, width, orientations), dtype=np.float32)
    from .tiles import tile_pixels

    gradient_max = max(float(gradient.sum()), 1.0)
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
                avoidance = gradient_sum / gradient_max
                unary[y, x, label] = (
                    alignment_weight * alignment
                    + avoidance_weight * avoidance
                )

    pairwise = np.full(
        (orientations, orientations),
        0.0,
        dtype=np.float32,
    )
    for i in range(orientations):
        for j in range(orientations):
            delta = abs(labels[i] - labels[j])
            circular = min(delta, np.pi / 2.0 - delta)
            pairwise[i, j] = smoothness_weight * circular

    neighbors = []
    for y in range(height):
        for x in range(width):
            site = y * width + x
            if x + 1 < width:
                neighbors.append((site, site + 1))
            if y + 1 < height:
                neighbors.append((site, site + width))
    neighbor_array = np.asarray(neighbors, dtype=np.int32)

    labels_result = _native.alpha_expansion(
        unary.reshape(height * width, orientations),
        pairwise,
        neighbor_array,
        iterations,
    )
    return labels_result.reshape(height, width)
