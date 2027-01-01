from __future__ import annotations

import numpy as np

from .tiles import (
    close_pairs,
    get_tile_overlap_table,
    tile_arrays,
    tile_index_map,
)


def angle_distance_matrix(orientations: int) -> np.ndarray:
    """|phi_a - phi_b| modulo pi/2 for every label pair (Eq. 9/16 V_pq)."""
    angles = np.pi / 2.0 * np.arange(orientations) / orientations
    direct = np.abs(angles[:, None] - angles[None, :])
    return np.minimum(direct, np.pi / 2.0 - direct)


def mosaic_energy(
    tiles,
    data_costs,
    tile_size: int,
    orientations: int,
    smoothness_weight: float,
    gap_weight: float = 1.0,
) -> float:
    """Exact energy of a kept-tile set, up to a constant.

    Returns ``sum(D_p(phi*_p) - gap_weight) + sum V_pq`` over kept tiles
    (``inf`` on overlap), i.e. the Eq. (12) energy over any fixed union
    ``S`` of candidate centres minus ``gap_weight * |S|``. The offset is
    constant when comparing two subsets of the same ``S`` (the
    stitching acceptance test), so ordering is preserved; do not
    compare values computed over different unions.
    """
    if not tiles:
        return 0.0

    xs, ys, labels = tile_arrays(tiles)
    energy = float(
        np.sum(data_costs[ys, xs, labels].astype(np.float64) - gap_weight)
    )
    i, j = close_pairs(xs, ys, None, None, tile_size)
    table = get_tile_overlap_table(tile_size, orientations)
    if np.any(
        table.overlap_areas(
            xs[j] - xs[i], ys[j] - ys[i], labels[i], labels[j]
        )
    ):
        return float("inf")
    distances = angle_distance_matrix(orientations)
    energy += smoothness_weight * float(distances[labels[i], labels[j]].sum())
    return float(energy)


def gap_energy(
    tiles,
    gradient: np.ndarray,
    tile_size: int,
    orientations: int,
    edge_weight: float = 0.015,
) -> float:
    """2007 acceptance energy, Eq. (12): |G(R)| + w_g * sum_t |g_t|.

    G(R) is the set of image pixels covered by no tile of R and |g_t|
    the Sobel magnitudes summed over T_t (``inf`` on overlap).
    """
    height, width = gradient.shape
    index, overlap = tile_index_map(
        height, width, *tile_arrays(tiles), tile_size, orientations
    )
    if overlap:
        return float("inf")
    covered = index >= 0
    gaps = covered.size - int(np.count_nonzero(covered))
    return float(gaps + edge_weight * float(gradient[covered].sum()))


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
    index, overlap = tile_index_map(
        height, width, *tile_arrays(tiles), tile_size, orientations
    )
    if overlap:
        return float("inf")
    covered = index >= 0
    gaps = height * width - int(np.count_nonzero(covered))
    return float(gaps + gradient_weight * float(gradient[covered].sum()))
