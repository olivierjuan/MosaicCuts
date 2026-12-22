from __future__ import annotations

import numpy as np

from . import _native
from .energy import angle_distance_matrix
from .layers import MosaicLayer
from .tiles import (
    Tile,
    close_pairs,
    get_tile_overlap_table,
    tile_arrays,
    tile_index_map,
)


OVERLAP_PENALTY = 1e12


def _split_layers(
    current: MosaicLayer,
    incoming: MosaicLayer,
) -> tuple[list[Tile], list[Tile]]:
    """Tiles of ``current`` and the tiles of ``incoming`` not in it.

    Graph nodes are numbered current first, then incoming. A tile kept
    by ``current`` has label 1, an incoming tile kept has label 0, so a
    (incoming, current) edge pays its forward capacity when both are
    kept and its reverse capacity when both are dropped.
    """
    keys = {
        (tile.center_x, tile.center_y, tile.orientation)
        for tile in current.tiles
    }
    pi = [
        tile
        for tile in dict.fromkeys(incoming.tiles)
        if (tile.center_x, tile.center_y, tile.orientation) not in keys
    ]
    return list(dict.fromkeys(current.tiles)), pi


def _hard_capacity(*finite: np.ndarray) -> float:
    # Hard constraint V = \infty: an overlap capacity must exceed the sum
    # of ALL finite capacities in the graph, otherwise a minimum cut
    # could sever the overlap edge instead.
    total = sum(float(np.sum(np.abs(values))) for values in finite)
    return max(OVERLAP_PENALTY, total + 1.0)


def _cut_and_select(
    pc: list[Tile],
    pi: list[Tile],
    cost0: np.ndarray,
    cost1: np.ndarray,
    edges: np.ndarray,
    weights: np.ndarray,
    reverse_weights: np.ndarray,
    height: int,
    width: int,
    tile_size: int,
    orientations: int,
) -> MosaicLayer:
    labels = _native.binary_cut(
        cost0,
        cost1,
        np.ascontiguousarray(edges, dtype=np.int32).reshape(-1, 2),
        np.ascontiguousarray(weights, dtype=np.float64),
        np.ascontiguousarray(reverse_weights, dtype=np.float64),
    )
    nc = len(pc)
    kept = [tile for index, tile in enumerate(pc) if labels[index] == 1]
    kept += [tile for index, tile in enumerate(pi) if labels[nc + index] == 0]

    index, overlap = tile_index_map(
        height, width, *tile_arrays(kept), tile_size, orientations
    )
    if overlap:
        raise AssertionError("stitching produced overlapping tiles")
    return MosaicLayer(tuple(kept), index >= 0)


def _node_map(
    tiles: list[Tile],
    first_node: int,
    height: int,
    width: int,
    tile_size: int,
    orientations: int,
) -> np.ndarray:
    """Per pixel, the node of the layer tile covering it, or -1."""
    index, _ = tile_index_map(
        height, width, *tile_arrays(tiles), tile_size, orientations
    )
    return np.where(index >= 0, index + first_node, -1)


def stitch_mosaic_layers_2007(
    current: MosaicLayer,
    incoming: MosaicLayer,
    height: int,
    width: int,
    tile_size: int,
    orientations: int,
    gradient: np.ndarray,
    edge_weight: float = 0.015,
) -> MosaicLayer:
    """Tile-preserving cut of the 2007 paper (Table 1, Eq. 9 and 11).

    Keeping tile s costs ``edge_weight * |g_s|``, the Sobel magnitudes
    summed over T_s; dropping it costs A_s, the pixels it alone covers.
    Overlapping tiles s, r pay infinity if both are kept and O_sr, their
    shared pixels, if both are dropped. The minimum is then
    ``|G(R)| - |G(Mc) & G(M)| + edge_weight * sum |g_t|`` (Eq. 11).
    Areas are counted on in-image pixels, as G is a subset of P.
    """
    pc, pi = _split_layers(current, incoming)
    nc = len(pc)
    count = nc + len(pi)
    current_nodes = _node_map(pc, 0, height, width, tile_size, orientations)
    incoming_nodes = _node_map(
        pi, nc, height, width, tile_size, orientations
    )
    in_current = current_nodes >= 0
    in_incoming = incoming_nodes >= 0

    # Each pixel lies in at most one tile per layer, so it is either
    # covered alone (A_s) or shared by exactly one pair (O_sr).
    edge_cost = np.bincount(
        current_nodes[in_current],
        weights=gradient[in_current],
        minlength=count,
    ) + np.bincount(
        incoming_nodes[in_incoming],
        weights=gradient[in_incoming],
        minlength=count,
    )
    alone = np.bincount(
        current_nodes[in_current & ~in_incoming], minlength=count
    ) + np.bincount(
        incoming_nodes[in_incoming & ~in_current], minlength=count
    )
    keep = edge_weight * edge_cost
    drop = alone.astype(np.float64)
    cost1 = np.concatenate([keep[:nc], drop[nc:]])
    cost0 = np.concatenate([drop[:nc], keep[nc:]])

    shared = in_current & in_incoming
    keys, overlap = np.unique(
        incoming_nodes[shared] * count + current_nodes[shared],
        return_counts=True,
    )
    pairs = np.stack(np.divmod(keys, count), axis=1)
    reverse_weights = overlap.astype(np.float64)
    weights = np.full(
        len(pairs), _hard_capacity(cost0, cost1, reverse_weights)
    )
    return _cut_and_select(
        pc, pi, cost0, cost1, pairs, weights, reverse_weights,
        height, width, tile_size, orientations,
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
    """Tile-preserving cut of the 2010 paper (Eq. 15 and 16)."""
    pc, pi = _split_layers(current, incoming)
    nc = len(pc)
    cx, cy, cl = tile_arrays(pc)
    ix, iy, il = tile_arrays(pi)

    data = data_costs[
        np.concatenate([cy, iy]),
        np.concatenate([cx, ix]),
        np.concatenate([cl, il]),
    ].astype(np.float64)
    gap = np.full(len(data), gap_weight, dtype=np.float64)
    cost1 = np.concatenate([data[:nc], gap[nc:]])
    cost0 = np.concatenate([gap[:nc], data[nc:]])

    pc_index, pi_index = close_pairs(cx, cy, ix, iy, tile_size)
    overlap = get_tile_overlap_table(tile_size, orientations).overlap_areas(
        ix[pi_index] - cx[pc_index],
        iy[pi_index] - cy[pc_index],
        cl[pc_index],
        il[pi_index],
    ) > 0
    weights = smoothness_weight * angle_distance_matrix(orientations)[
        cl[pc_index], il[pi_index]
    ]
    weights[overlap] = 0.0
    if np.any(overlap):
        # Eq. (8) and (16): V_pq = \infty for overlapping tiles.
        weights[overlap] = _hard_capacity(cost0, cost1, weights)
    edges = np.stack([nc + pi_index, pc_index], axis=1)
    reverse_weights = np.zeros(len(edges), dtype=np.float64)

    return _cut_and_select(
        pc, pi, cost0, cost1, edges, weights, reverse_weights,
        height, width, tile_size, orientations,
    )
