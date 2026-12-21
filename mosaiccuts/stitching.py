from __future__ import annotations

import numpy as np

from . import _native
from .layers import MosaicLayer
from .tiles import Tile, get_tile_overlap_table, tile_pixels


OVERLAP_PENALTY = 1e12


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
    data_costs: np.ndarray,
    gap_weight: float = 1.0,
    smoothness_weight: float = 20.0,
) -> MosaicLayer:
    pc: dict[tuple[int, int, int], Tile] = {}
    for tile in current.tiles:
        pc[(tile.center_x, tile.center_y, tile.orientation)] = tile

    pi: dict[tuple[int, int, int], Tile] = {}
    for tile in incoming.tiles:
        key = (tile.center_x, tile.center_y, tile.orientation)
        if key not in pc:
            pi[key] = tile

    keys = list(pc.values()) + list(pi.values())
    pc_keys = set(pc)
    pi_keys = set(pi)
    nodes: dict[tuple[int, int, int], int] = {
        key: index
        for index, key in enumerate(list(pc) + list(pi))
    }

    cost0 = np.empty(len(keys), dtype=np.float64)
    cost1 = np.empty(len(keys), dtype=np.float64)
    for key, tile in pc.items():
        index = nodes[key]
        data = float(data_costs[tile.center_y, tile.center_x, tile.orientation])
        cost0[index] = gap_weight
        cost1[index] = data
    for key, tile in pi.items():
        index = nodes[key]
        data = float(data_costs[tile.center_y, tile.center_x, tile.orientation])
        cost0[index] = data
        cost1[index] = gap_weight

    overlap_table = get_tile_overlap_table(tile_size, orientations)
    threshold = np.sqrt(2.0) * tile_size
    # Hard constraint for V_pq = \infty (Eq. 8 & 16): capacity must exceed
    # the sum of all finite terminal and edge costs to guarantee non-overlap.
    total_terminal_cost = float(np.sum(np.abs(cost0)) + np.sum(np.abs(cost1)))
    infinite_capacity = max(OVERLAP_PENALTY, total_terminal_cost * 2.0 + 1.0)

    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    reverse_weights: list[float] = []

    for pc_key in pc_keys:
        pc_tile = pc[pc_key]
        for pi_key in pi_keys:
            pi_tile = pi[pi_key]
            dx = pi_tile.center_x - pc_tile.center_x
            dy = pi_tile.center_y - pc_tile.center_y
            if dx * dx + dy * dy > threshold * threshold:
                continue

            overlap = overlap_table.overlaps(
                dx, dy, pc_tile.orientation, pi_tile.orientation
            )
            if overlap:
                weight = infinite_capacity
            else:
                direct = abs(
                    np.pi / 2.0 * pc_tile.orientation / orientations
                    - np.pi / 2.0 * pi_tile.orientation / orientations
                )
                weight = smoothness_weight * min(
                    direct,
                    np.pi / 2.0 - direct,
                )

            edges.append((nodes[pi_key], nodes[pc_key]))
            weights.append(float(weight))
            reverse_weights.append(0.0)

    if edges:
        edge_array = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
        weight_array = np.asarray(weights, dtype=np.float64)
        reverse_array = np.asarray(reverse_weights, dtype=np.float64)
        labels = _native.binary_cut(
            cost0,
            cost1,
            edge_array,
            weight_array,
            reverse_array,
        )
    else:
        labels = _native.binary_cut(
            cost0,
            cost1,
            np.empty((0, 2), dtype=np.int32),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )

    selected: list[Tile] = []
    occupied = np.zeros((height, width), dtype=bool)
    for key, tile in pc.items():
        if labels[nodes[key]] != 1:
            continue
        py, px = tile_mask(
            tile, height, width, tile_size, orientations
        )
        if np.any(occupied[py, px]):
            raise AssertionError("stitching produced overlapping current tiles")
        occupied[py, px] = True
        selected.append(tile)
    for key, tile in pi.items():
        if labels[nodes[key]] != 0:
            continue
        py, px = tile_mask(
            tile, height, width, tile_size, orientations
        )
        if np.any(occupied[py, px]):
            raise AssertionError("stitching produced overlapping tiles")
        occupied[py, px] = True
        selected.append(tile)

    return MosaicLayer(tuple(selected), occupied)
