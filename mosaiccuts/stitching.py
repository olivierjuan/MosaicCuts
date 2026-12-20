from __future__ import annotations

import numpy as np

from . import _native
from .layers import MosaicLayer
from .tiles import Tile, tile_pixels


def tile_mask(
    tile: Tile,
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


def stitch_mosaic_layers(
    current: MosaicLayer,
    incoming: MosaicLayer,
    height: int,
    width: int,
    tile_size: int,
    orientations: int,
    gradient: np.ndarray,
    edge_weight: float = 0.015,
) -> MosaicLayer:
    tiles = list(current.tiles) + list(incoming.tiles)
    unique: dict[tuple[int, int, int], Tile] = {}
    masks: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}

    for tile in tiles:
        key = (tile.center_x, tile.center_y, tile.orientation)
        if key in unique:
            continue
        unique[key] = tile
        masks[key] = tile_mask(
            tile,
            height,
            width,
            tile_size,
            orientations,
        )

    keys = list(unique)
    cost_keep = np.zeros(len(keys), dtype=np.float64)
    cost_remove = np.empty(len(keys), dtype=np.float64)

    for i, key in enumerate(keys):
        py, px = masks[key]
        exclusive = int(py.size)
        gradient_sum = float(gradient[py, px].sum()) if py.size else 0.0
        cost_keep[i] = 0.0
        cost_remove[i] = exclusive + edge_weight * gradient_sum

    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    pixel_sets: list[set[int]] = []
    bounds: list[tuple[int, int, int, int]] = []
    for key in keys:
        py, px = masks[key]
        pixel_sets.append(set(
            (int(y) * width + int(x))
            for y, x in zip(py, px)
        ))
        if py.size:
            bounds.append((
                int(py.min()),
                int(py.max()),
                int(px.min()),
                int(px.max()),
            ))
        else:
            bounds.append((0, -1, 0, -1))

    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            y0_i, y1_i, x0_i, x1_i = bounds[i]
            y0_j, y1_j, x0_j, x1_j = bounds[j]
            if y1_i < y0_j or y1_j < y0_i or x1_i < x0_j or x1_j < x0_i:
                continue
            overlap = len(pixel_sets[i].intersection(pixel_sets[j]))
            if overlap:
                edges.append((i, j))
                weights.append(float(overlap))

    edge_array = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
    weight_array = np.asarray(weights, dtype=np.float64)
    if edge_array.size:
        labels = _native.binary_cut(
            cost_keep,
            cost_remove,
            edge_array,
            weight_array,
        )
    else:
        labels = np.zeros(len(keys), dtype=np.int32)

    selected: list[Tile] = []
    occupied = np.zeros((height, width), dtype=bool)
    for i, key in enumerate(keys):
        if labels[i] == 1:
            continue
        py, px = masks[key]
        if np.any(occupied[py, px]):
            continue
        occupied[py, px] = True
        selected.append(unique[key])

    return MosaicLayer(tuple(selected), occupied)
