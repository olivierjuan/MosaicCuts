from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .tiles import Tile, njit, tile_pixels


@dataclass(frozen=True)
class MosaicLayer:
    tiles: tuple[Tile, ...]
    occupied: np.ndarray


def _greedy_layer_kernel(
    order: np.ndarray,
    field: np.ndarray,
    offsets_y: np.ndarray,
    offsets_x: np.ndarray,
    offset_start: np.ndarray,
    occupied_padded: np.ndarray,
    pad: int,
    center_covered: np.ndarray,
    disjoint: bool,
) -> np.ndarray:
    """Greedy non-overlapping placement along ``order`` (one layer).

    ``occupied_padded`` is an occupancy grid with a margin of ``pad`` pixels
    around the image. Footprints are marked unclipped, so two tiles overlap
    here exactly when ``TileOverlapTable.overlaps`` says they do, even if
    the shared pixels lie outside the image.
    """
    height, width = field.shape
    selected = np.empty(order.size, dtype=np.int64)
    count = 0
    for k in range(order.size):
        flat = order[k]
        y = flat // width
        x = flat - y * width
        if disjoint and center_covered[y, x]:
            continue
        if occupied_padded[y + pad, x + pad]:
            continue
        label = field[y, x]
        begin = offset_start[label]
        stop = offset_start[label + 1]
        free = True
        for i in range(begin, stop):
            if occupied_padded[y + pad + offsets_y[i], x + pad + offsets_x[i]]:
                free = False
                break
        if not free:
            continue
        for i in range(begin, stop):
            occupied_padded[y + pad + offsets_y[i], x + pad + offsets_x[i]] = True
        center_covered[y, x] = True
        selected[count] = flat
        count += 1
    return selected[:count]


if njit is not None:
    _greedy_layer = njit(cache=True)(_greedy_layer_kernel)
else:  # pragma: no cover - pure Python fallback
    _greedy_layer = _greedy_layer_kernel


def _tile_footprints(
    tile_size: int, orientations: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Unclipped pixel offsets of a tile for every orientation label."""
    pad = int(np.ceil(np.sqrt(2.0) * tile_size / 2.0)) + 1
    canvas = 2 * pad + 1
    ys: list[np.ndarray] = []
    xs: list[np.ndarray] = []
    start = [0]
    for label in range(orientations):
        angle = np.pi / 2.0 * label / orientations
        py, px = tile_pixels(canvas, canvas, pad, pad, tile_size, angle)
        ys.append(py - pad)
        xs.append(px - pad)
        start.append(start[-1] + py.size)
    return (
        np.concatenate(ys).astype(np.int64),
        np.concatenate(xs).astype(np.int64),
        np.asarray(start, dtype=np.int64),
        pad,
    )


def generate_mosaic_layers(
    height: int,
    width: int,
    orientation_field: np.ndarray,
    tile_size: int,
    orientations: int,
    seed: int | None = None,
    max_layers: int | None = None,
    seed_from_uncovered: bool = True,
    disjoint: bool = False,
    callback: Callable[[int, int, int], None] | None = None,
) -> list[MosaicLayer]:
    """Build candidate mosaic layers.

    Each layer starts at a seed pixel ``s`` and greedily places the
    candidate tiles (centre ``p``, orientation ``field[p]``) in order of
    increasing distance to ``s``, skipping any tile that would overlap.
    Layers are built until every pixel has been a tile centre.

    With ``disjoint=False`` (2010 paper, §6.2.1) a candidate tile may appear
    in several layers. With ``disjoint=True`` (2007 paper, §3.3) every
    candidate tile belongs to exactly one layer: centres already used by a
    previous layer are skipped.

    ``callback(layer_count, covered_centres, total_centres)`` is called after
    each layer.
    """
    rng = np.random.default_rng(seed)
    field = np.ascontiguousarray(orientation_field, dtype=np.int64)
    center_covered = np.zeros((height, width), dtype=np.bool_)
    covered_count = 0
    layers: list[MosaicLayer] = []
    max_layers = max_layers if max_layers is not None else height * width

    offsets_y, offsets_x, offset_start, pad = _tile_footprints(
        tile_size, orientations
    )
    yy = np.arange(height, dtype=np.int64)[:, None]
    xx = np.arange(width, dtype=np.int64)[None, :]

    while covered_count < height * width:
        if seed_from_uncovered or disjoint:
            uncovered = np.flatnonzero(~center_covered.ravel())
            s = int(uncovered[int(rng.integers(uncovered.size))])
        else:
            s = int(rng.integers(height * width))
        sy, sx = divmod(s, width)

        distances = (yy - sy) ** 2 + (xx - sx) ** 2
        order = np.argsort(distances.ravel(), kind="stable")

        occupied_padded = np.zeros(
            (height + 2 * pad, width + 2 * pad), dtype=np.bool_
        )
        chosen = _greedy_layer(
            order,
            field,
            offsets_y,
            offsets_x,
            offset_start,
            occupied_padded,
            pad,
            center_covered,
            disjoint,
        )
        covered_count = int(np.count_nonzero(center_covered))

        if chosen.size:
            tiles = tuple(
                Tile(
                    center_x=int(flat % width),
                    center_y=int(flat // width),
                    orientation=int(field.flat[flat]),
                    average_colour=(0.0, 0.0, 0.0),
                )
                for flat in chosen
            )
            occupied = occupied_padded[pad:pad + height, pad:pad + width].copy()
            layers.append(MosaicLayer(tiles, occupied))
        if callback is not None:
            callback(len(layers), covered_count, height * width)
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
