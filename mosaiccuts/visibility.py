from __future__ import annotations

import numpy as np

from . import _native
from .orientation import compute_data_costs
from .tiles import Tile, tile_pixels


# Finite numeric substitute for the paper's infinite overlap penalty.
OVERLAP_PENALTY = 1e12


def optimize_visibility(
    image: np.ndarray,
    orientation_field: np.ndarray,
    gradient: np.ndarray,
    tile_size: int,
    orientations: int,
    seed: int | None = None,
    alignment_weight: float = -50.0,
    avoidance_weight: float = 20.0,
) -> tuple[Tile, ...]:
    del seed
    height, width = image.shape[:2]
    step = max(1, tile_size * 2)
    candidates: list[Tile] = []
    masks: list[tuple[np.ndarray, np.ndarray]] = []

    for y in range(step // 2, height, step):
        for x in range(step // 2, width, step):
            label = int(orientation_field[y, x]) % orientations
            angle = np.pi / 2.0 * label / orientations
            py, px = tile_pixels(
                height,
                width,
                x,
                y,
                tile_size,
                angle,
            )
            if py.size == 0:
                continue
            candidates.append(Tile(
                center_x=x,
                center_y=y,
                orientation=label,
                average_colour=(0.0, 0.0, 0.0),
            ))
            masks.append((py, px))

    if not candidates:
        return ()

    data_costs = compute_data_costs(
        image,
        gradient,
        tile_size,
        orientations,
        alignment_weight=alignment_weight,
        avoidance_weight=avoidance_weight,
    )
    cost_keep = np.empty(len(candidates), dtype=np.float64)
    cost_remove = np.ones(len(candidates), dtype=np.float64)
    for i, tile in enumerate(candidates):
        cost_keep[i] = float(
            data_costs[
                tile.center_y,
                tile.center_x,
                tile.orientation,
            ]
        )

    pixel_sets = [
        set(
            int(y) * width + int(x)
            for y, x in zip(py, px)
        )
        for py, px in masks
    ]
    bounds = []
    for py, px in masks:
        if py.size:
            bounds.append((
                int(py.min()),
                int(py.max()),
                int(px.min()),
                int(px.max()),
            ))
        else:
            bounds.append((0, -1, 0, -1))

    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            y0_i, y1_i, x0_i, x1_i = bounds[i]
            y0_j, y1_j, x0_j, x1_j = bounds[j]
            if y1_i < y0_j or y1_j < y0_i or x1_i < x0_j or x1_j < x0_i:
                continue
            overlap = len(pixel_sets[i].intersection(pixel_sets[j]))
            if overlap:
                edges.append((i, j))
                weights.append(OVERLAP_PENALTY)

    if edges:
        edge_array = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
        weight_array = np.asarray(weights, dtype=np.float64)
        labels = _native.binary_cut(
            cost_keep,
            cost_remove,
            edge_array,
            weight_array,
        )
    else:
        labels = np.zeros(len(candidates), dtype=np.int32)

    selected: list[Tile] = []
    occupied = np.zeros((height, width), dtype=bool)
    for i, tile in enumerate(candidates):
        if labels[i] != 0:
            continue
        py, px = masks[i]
        if np.any(occupied[py, px]):
            continue
        occupied[py, px] = True
        pixels = image[py, px]
        colour = tuple(float(value) for value in pixels.mean(axis=0))
        selected.append(Tile(
            center_x=tile.center_x,
            center_y=tile.center_y,
            orientation=tile.orientation,
            average_colour=colour,
        ))

    return tuple(selected)
