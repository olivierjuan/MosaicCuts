from __future__ import annotations

import numpy as np

from .tiles import tile_pixels


def _tile_mask(
    tile,
    height: int,
    width: int,
    tile_size: int,
    orientations: int,
) -> tuple[np.ndarray, np.ndarray]:
    angle = np.pi / 2.0 * tile.orientation / orientations
    return tile_pixels(
        height,
        width,
        tile.center_x,
        tile.center_y,
        tile_size,
        angle,
    )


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

    height, width = data_costs.shape[:2]
    masks: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    pixel_sets: dict[tuple[int, int, int], set[int]] = {}
    threshold = np.sqrt(2.0) * tile_size

    for tile in tiles:
        key = (tile.center_x, tile.center_y, tile.orientation)
        py, px = _tile_mask(
            tile,
            height,
            width,
            tile_size,
            orientations,
        )
        masks[key] = (py, px)
        pixel_sets[key] = {
            int(y) * width + int(x)
            for y, x in zip(py, px)
        }

    energy = 0.0
    keys = list(masks)
    for key in keys:
        x, y, label = key
        data = data_costs[y, x, label]
        energy += float(data) - gap_weight

    for i, key_a in enumerate(keys):
        x_a, y_a, label_a = key_a
        for key_b in keys[i + 1 :]:
            x_b, y_b, label_b = key_b
            distance = np.hypot(x_a - x_b, y_a - y_b)
            if distance > threshold:
                continue
            if pixel_sets[key_a].intersection(pixel_sets[key_b]):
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
