from __future__ import annotations

import numpy as np

from .tiles import get_tile_overlap_table


def _modular_angle_distance(
    label_a: int,
    label_b: int,
    orientations: int,
) -> float:
    a = np.pi / 2.0 * label_a / orientations
    b = np.pi / 2.0 * label_b / orientations
    direct = abs(a - b)
    return float(min(direct, np.pi / 2.0 - direct))


def mosaic_energy(
    tiles,
    data_costs,
    tile_size: int,
    orientations: int,
    smoothness_weight: float,
    gap_weight: float = 1.0,
) -> float:
    if not tiles:
        return 0.0

    overlap_table = get_tile_overlap_table(tile_size, orientations)
    threshold = np.sqrt(2.0) * tile_size

    keys = [(tile.center_x, tile.center_y, tile.orientation) for tile in tiles]

    energy = 0.0
    for key in keys:
        x, y, label = key
        data = data_costs[y, x, label]
        energy += float(data) - gap_weight

    # Pairs i < j within sqrt(2)*tSize, in the order of the former nested
    # loops; the smoothing terms are added one by one so that the result is
    # bit-for-bit the same as the sequential sum.
    arr = np.asarray(keys, dtype=np.int64).reshape(-1, 3)
    dx_all = arr[None, :, 0] - arr[:, None, 0]
    dy_all = arr[None, :, 1] - arr[:, None, 1]
    close = dx_all * dx_all + dy_all * dy_all <= threshold * threshold
    close &= np.triu(np.ones_like(close, dtype=bool), k=1)
    rows, cols = np.nonzero(close)
    if rows.size:
        label_a = arr[rows, 2]
        label_b = arr[cols, 2]
        if np.any(overlap_table.overlaps_many(
            dx_all[rows, cols], dy_all[rows, cols], label_a, label_b
        )):
            return float("inf")
        a = np.pi / 2.0 * label_a / orientations
        b = np.pi / 2.0 * label_b / orientations
        direct = np.abs(a - b)
        distances = np.minimum(direct, np.pi / 2.0 - direct)
        for distance in distances.tolist():
            energy += smoothness_weight * distance

    return float(energy)


def gap_energy_2007(
    tiles,
    height: int,
    width: int,
    tile_size: int,
    orientations: int,
    gradient: np.ndarray,
    gradient_weight: float = 1.0,
) -> float:
    """Eq. (12) of Liu, Veksler, Juan (2007): ``|G(R)| + wg * sum |g_t|``.

    ``G(R)`` is the set of image pixels covered by no tile and ``|g_t|`` the
    sum of the gradient magnitude over the pixels of tile ``t``. Returns
    ``inf`` if two tiles overlap.
    """
    from .tiles import tile_pixels

    occupied = np.zeros((height, width), dtype=bool)
    gradient_sum = 0.0
    for tile in tiles:
        angle = np.pi / 2.0 * tile.orientation / orientations
        py, px = tile_pixels(
            height, width, tile.center_x, tile.center_y, tile_size, angle
        )
        if np.any(occupied[py, px]):
            return float("inf")
        occupied[py, px] = True
        gradient_sum += float(gradient[py, px].sum())
    gaps = height * width - int(np.count_nonzero(occupied))
    return float(gaps + gradient_weight * gradient_sum)
