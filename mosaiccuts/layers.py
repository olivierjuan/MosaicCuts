from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ._jit import jit
from .tiles import (
    Tile,
    eligible_centres,
    get_tile_overlap_table,
    tile_arrays,
    tile_pixels,
)


@dataclass(frozen=True)
class MosaicLayer:
    tiles: tuple[Tile, ...]
    occupied: np.ndarray

    @functools.cached_property
    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Centre x, centre y and label of the tiles (see tile_arrays)."""
        return tile_arrays(self.tiles)


@jit()
def _greedy_layer(
    sy, sx, order_dy, order_dx, eligible, field,
    offsets_y, offsets_x, counts, pad, occupied, accepted,
    used_centers, disjoint,
):
    # occupied is the image padded by ``pad`` on every side, so tiles are
    # tested unclipped, exactly as the overlap table compares them.
    height, width = eligible.shape
    count = 0
    for index in range(order_dy.shape[0]):
        y = sy + order_dy[index]
        x = sx + order_dx[index]
        if y < 0 or y >= height or x < 0 or x >= width:
            continue
        # The centre pixel belongs to its own tile, so a covered centre
        # is rejected before scanning the tile.
        if (
            not eligible[y, x]
            or occupied[y + pad, x + pad]
            or (disjoint and used_centers[y, x])
        ):
            continue
        label = field[y, x]
        free = True
        for k in range(counts[label]):
            if occupied[y + pad + offsets_y[label, k], x + pad + offsets_x[label, k]]:
                free = False
                break
        if not free:
            continue
        for k in range(counts[label]):
            occupied[y + pad + offsets_y[label, k], x + pad + offsets_x[label, k]] = True
        used_centers[y, x] = True
        accepted[count] = y * width + x
        count += 1
    return count


def generate_mosaic_layers(
    height: int,
    width: int,
    orientation_field: np.ndarray,
    tile_size: int,
    orientations: int,
    seed: int | None = None,
    max_layers: int | None = None,
    seed_from_uncovered: bool = False,
    min_visibility: float = 0.5,
    disjoint: bool = False,
    callback: Callable[[int, int, int], None] | None = None,
) -> list[MosaicLayer]:
    """Build candidate mosaic layers.

    Each layer starts at a seed pixel ``s`` and greedily places the
    candidate tiles (centre ``p``, orientation ``field[p]``) in order of
    increasing distance to ``s``, skipping any tile that would overlap.
    Layers are built until every eligible centre has been used (or
    ``max_layers`` layers have been built).

    With ``disjoint=False`` (2010 paper, §6.2.1) a candidate tile may appear
    in several layers. With ``disjoint=True`` (2007 paper, §3.3) every
    candidate tile belongs to exactly one layer: centres already used by a
    previous layer are skipped.

    Only centres whose tile keeps at least ``min_visibility`` of its area
    inside the image can host a tile (see ``eligible_centres``); the union
    of layers covers exactly those centres. ``callback(layer_count,
    covered_centres, eligible_centres)`` runs before the first layer and
    after each layer.
    """
    rng = np.random.default_rng(seed)
    eligible = eligible_centres(
        orientation_field, tile_size, orientations, min_visibility
    )
    eligible_count = int(np.count_nonzero(eligible))
    field = np.ascontiguousarray(orientation_field, dtype=np.int64)
    used_centers = np.zeros((height, width), dtype=bool)
    covered_count = 0
    layers: list[MosaicLayer] = []
    max_layers = max_layers if max_layers is not None else height * width

    table = get_tile_overlap_table(tile_size, orientations)
    pad = table.reach
    # Pixels by increasing distance from s, ties in row-major order: the
    # order of a stable argsort of the distances, computed once as
    # offsets from s instead of once per layer.
    dy, dx = np.mgrid[-height + 1 : height, -width + 1 : width]
    dy = dy.ravel()
    dx = dx.ravel()
    order = np.lexsort((dx, dy, dy * dy + dx * dx))
    order_dy = np.ascontiguousarray(dy[order], dtype=np.int64)
    order_dx = np.ascontiguousarray(dx[order], dtype=np.int64)
    accepted = np.empty(height * width, dtype=np.int64)

    if callback is not None:
        callback(0, 0, eligible_count)
    force_uncovered = False
    while covered_count < eligible_count:
        covered_before = covered_count
        if seed_from_uncovered or force_uncovered or disjoint:
            uncovered = np.flatnonzero(eligible & ~used_centers)
            s = int(uncovered[int(rng.integers(len(uncovered)))])
        else:
            s = int(rng.integers(height * width))
        sy, sx = divmod(s, width)

        occupied = np.zeros((height + 2 * pad, width + 2 * pad), dtype=bool)
        count = _greedy_layer(
            sy, sx, order_dy, order_dx, eligible, field,
            table.offsets_y, table.offsets_x, table.areas, pad,
            occupied, accepted, used_centers, disjoint,
        )
        if count:
            flat = accepted[:count]
            ys, xs = np.divmod(flat, width)
            labels = field.ravel()[flat]
            tiles = tuple(
                Tile(
                    center_x=x,
                    center_y=y,
                    orientation=label,
                    average_colour=(0.0, 0.0, 0.0),
                )
                for x, y, label in zip(
                    xs.tolist(), ys.tolist(), labels.tolist()
                )
            )
            layers.append(MosaicLayer(
                tiles,
                occupied[pad : pad + height, pad : pad + width].copy(),
            ))
        covered_count = int(np.count_nonzero(used_centers))
        force_uncovered = covered_count == covered_before
        if callback is not None:
            callback(len(layers), covered_count, eligible_count)
        if len(layers) >= max_layers:
            break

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
