from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tiles import Tile, tile_pixels


@dataclass(frozen=True)
class MosaicLayer:
    tiles: tuple[Tile, ...]
    occupied: np.ndarray


def generate_mosaic_layers(
    height: int,
    width: int,
    orientation_field: np.ndarray,
    tile_size: int,
    orientations: int,
    seed: int | None = None,
    max_layers: int = 100,
) -> list[MosaicLayer]:
    rng = np.random.default_rng(seed)
    center_step = max(1, tile_size)
    centers = [
        (y, x)
        for y in range(center_step // 2, height, center_step)
        for x in range(center_step // 2, width, center_step)
    ]
    rng.shuffle(centers)

    all_candidates: dict[tuple[int, int], Tile] = {}
    tile_masks: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for y, x in centers:
        label = int(orientation_field[y, x])
        angle = np.pi / 2.0 * label / orientations
        py, px = tile_pixels(height, width, x, y, tile_size, angle)
        if py.size == 0:
            continue
        tile_masks[(x, y)] = (py, px)
        all_candidates[(x, y)] = Tile(
            center_x=x,
            center_y=y,
            orientation=label,
            average_colour=(0.0, 0.0, 0.0),
        )

    assigned: set[tuple[int, int]] = set()
    layers: list[MosaicLayer] = []

    for center in centers:
        y, x = center
        if (x, y) in assigned:
            continue

        occupied = np.zeros((height, width), dtype=bool)
        selected: list[Tile] = []
        remaining = [
            candidate
            for candidate in centers
            if (candidate[1], candidate[0]) not in assigned
        ]
        rng.shuffle(remaining)

        seed_key = (x, y)
        seed_mask = tile_masks.get(seed_key)
        if seed_mask is None:
            continue
        seed_y, seed_x = seed_mask
        if np.any(occupied[seed_y, seed_x]):
            continue
        occupied[seed_y, seed_x] = True
        selected.append(all_candidates[seed_key])
        assigned.add(seed_key)

        for cy, cx in remaining:
            key = (cx, cy)
            if key in assigned:
                continue
            mask = tile_masks.get(key)
            if mask is None:
                continue
            py, px = mask
            if np.any(occupied[py, px]):
                continue

            occupied[py, px] = True
            selected.append(all_candidates[key])
            assigned.add(key)

        if selected:
            layers.append(MosaicLayer(tuple(selected), occupied))
        if len(layers) >= max_layers:
            break

    if assigned != set(all_candidates):
        for y, x in centers:
            key = (x, y)
            if key not in assigned:
                occupied = np.zeros((height, width), dtype=bool)
                mask = tile_masks.get(key)
                if mask is not None:
                    py, px = mask
                    occupied[py, px] = True
                    layers.append(MosaicLayer((all_candidates[key],), occupied))
                    assigned.add(key)

    return layers


def validate_no_overlap(
    layer: MosaicLayer,
    tile_size: int,
    orientations: int = 32,
) -> bool:
    height, width = layer.occupied.shape
    coverage = np.zeros((height, width), dtype=np.uint16)
    for tile in layer.tiles:
        angle = np.pi / 2.0 * tile.orientation / orientations
        py, px = tile_pixels(
            height,
            width,
            tile.center_x,
            tile.center_y,
            tile_size,
            angle,
        )
        if py.size == 0:
            continue
        coverage[py, px] += 1
    return bool(np.all(coverage <= 1))
