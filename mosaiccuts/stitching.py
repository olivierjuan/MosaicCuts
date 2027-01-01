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

    # Candidate pairs (pc, pi) within sqrt(2)*tSize, found by broadcasting.
    # Rows and columns follow the iteration order of pc_keys and pi_keys so
    # the edge order is that of the former nested loops.
    pc_order = list(pc_keys)
    pi_order = list(pi_keys)
    edges_found = False
    if pc_order and pi_order:
        pc_arr = np.asarray(pc_order, dtype=np.int64).reshape(-1, 3)
        pi_arr = np.asarray(pi_order, dtype=np.int64).reshape(-1, 3)
        dx_all = pi_arr[None, :, 0] - pc_arr[:, None, 0]
        dy_all = pi_arr[None, :, 1] - pc_arr[:, None, 1]
        close = dx_all * dx_all + dy_all * dy_all <= threshold * threshold
        rows, cols = np.nonzero(close)
        if rows.size:
            edges_found = True
            label_c = pc_arr[rows, 2]
            label_i = pi_arr[cols, 2]
            overlap = overlap_table.overlaps_many(
                dx_all[rows, cols], dy_all[rows, cols], label_c, label_i
            )
            direct = np.abs(
                np.pi / 2.0 * label_c / orientations
                - np.pi / 2.0 * label_i / orientations
            )
            smooth = smoothness_weight * np.minimum(direct, np.pi / 2.0 - direct)
            weight_array = np.where(overlap, infinite_capacity, smooth).astype(
                np.float64
            )
            pc_nodes = np.asarray([nodes[key] for key in pc_order], dtype=np.int32)
            pi_nodes = np.asarray([nodes[key] for key in pi_order], dtype=np.int32)
            edge_array = np.stack([pi_nodes[cols], pc_nodes[rows]], axis=1)
            reverse_array = np.zeros(rows.size, dtype=np.float64)

    if edges_found:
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


def stitch_mosaic_layers_2007(
    current: MosaicLayer,
    incoming: MosaicLayer,
    height: int,
    width: int,
    tile_size: int,
    orientations: int,
    gradient: np.ndarray,
    gradient_weight: float = 1.0,
) -> MosaicLayer:
    """Stitch two layers with the energy of Liu, Veksler, Juan (2007).

    Table 1 (b, c) and Eq. (9) of "Simulating Classic Mosaics with Graph
    Cuts": a kept tile ``s`` costs ``wg * |g_s|``, a removed tile costs
    ``A_s``, the number of its pixels covered by no tile of the other layer.
    For overlapping tiles ``s`` of the current layer and ``r`` of the
    incoming layer, keeping both costs infinity and removing both costs
    ``O_sr``, the size of ``T_s ∩ T_r``. The neighbourhood is restricted to
    overlapping pairs; there is no orientation smoothing.

    Both layers must be overlap-free, so a pixel is covered at most twice and
    for every finite labelling the graph energy equals
    ``|G(R)| - |G(M) ∩ G(Mc)| + wg * sum_{t in R \\ common} |g_t|``.
    Tiles present in both layers are kept without entering the graph.
    """
    current_keys = {
        (tile.center_x, tile.center_y, tile.orientation): tile
        for tile in current.tiles
    }
    incoming_keys = {
        (tile.center_x, tile.center_y, tile.orientation): tile
        for tile in incoming.tiles
    }
    common = [tile for key, tile in current_keys.items() if key in incoming_keys]
    pc = [tile for key, tile in current_keys.items() if key not in incoming_keys]
    pi = [tile for key, tile in incoming_keys.items() if key not in current_keys]
    nc = len(pc)
    ni = len(pi)

    masks_c = [tile_mask(t, height, width, tile_size, orientations) for t in pc]
    masks_i = [tile_mask(t, height, width, tile_size, orientations) for t in pi]

    id_c = np.full((height, width), -1, dtype=np.int64)
    id_i = np.full((height, width), -1, dtype=np.int64)
    for index, (py, px) in enumerate(masks_c):
        id_c[py, px] = index
    for index, (py, px) in enumerate(masks_i):
        id_i[py, px] = index

    cost0 = np.empty(nc + ni, dtype=np.float64)
    cost1 = np.empty(nc + ni, dtype=np.float64)
    for index, (py, px) in enumerate(masks_c):
        exclusive = float(np.count_nonzero(id_i[py, px] < 0))
        gradient_sum = float(gradient[py, px].sum())
        cost0[index] = exclusive  # removed
        cost1[index] = gradient_weight * gradient_sum  # kept
    for index, (py, px) in enumerate(masks_i):
        exclusive = float(np.count_nonzero(id_c[py, px] < 0))
        gradient_sum = float(gradient[py, px].sum())
        cost0[nc + index] = gradient_weight * gradient_sum  # kept
        cost1[nc + index] = exclusive  # removed

    both = (id_c >= 0) & (id_i >= 0)
    if np.any(both):
        pair_codes = id_c[both] * max(ni, 1) + id_i[both]
        codes, counts = np.unique(pair_codes, return_counts=True)
        s_index = codes // max(ni, 1)
        r_index = codes % max(ni, 1)
        edge_array = np.stack(
            [nc + r_index, s_index],
            axis=1,
        ).astype(np.int32)
        total = float(np.sum(np.abs(cost0)) + np.sum(np.abs(cost1)))
        total += float(counts.sum())
        infinite_capacity = max(OVERLAP_PENALTY, 2.0 * total + 1.0)
        weight_array = np.full(len(codes), infinite_capacity, dtype=np.float64)
        reverse_array = counts.astype(np.float64)
    else:
        edge_array = np.empty((0, 2), dtype=np.int32)
        weight_array = np.empty((0,), dtype=np.float64)
        reverse_array = np.empty((0,), dtype=np.float64)

    if nc + ni:
        labels = _native.binary_cut(
            cost0,
            cost1,
            edge_array,
            weight_array,
            reverse_array,
        )
    else:
        labels = np.empty((0,), dtype=np.int32)

    selected: list[Tile] = list(common)
    selected.extend(tile for index, tile in enumerate(pc) if labels[index] == 1)
    selected.extend(
        tile for index, tile in enumerate(pi) if labels[nc + index] == 0
    )

    occupied = np.zeros((height, width), dtype=bool)
    for tile in selected:
        py, px = tile_mask(tile, height, width, tile_size, orientations)
        assert not np.any(occupied[py, px]), "2007 stitching produced overlap"
        occupied[py, px] = True
    return MosaicLayer(tuple(selected), occupied)
