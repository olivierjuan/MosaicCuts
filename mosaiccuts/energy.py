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

    for i, key_a in enumerate(keys):
        x_a, y_a, label_a = key_a
        for key_b in keys[i + 1 :]:
            x_b, y_b, label_b = key_b
            dx = x_b - x_a
            dy = y_b - y_a
            if dx * dx + dy * dy > threshold * threshold:
                continue
            if overlap_table.overlaps(dx, dy, label_a, label_b):
                return float("inf")
            energy += (
                smoothness_weight
                * _modular_angle_distance(
                    label_a,
                    label_b,
                    orientations,
                )
            )

    return float(energy)
