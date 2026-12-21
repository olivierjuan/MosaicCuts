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
    max_layers: int | None = None,
) -> list[MosaicLayer]:
    rng = np.random.default_rng(seed)
    centers = [(y, x) for y in range(height) for x in range(width)]
    center_covered: set[tuple[int, int]] = set()
    layers: list[MosaicLayer] = []
    max_layers = max_layers if max_layers is not None else height * width

    while len(center_covered) < height * width:
        uncovered = [
            center
            for center in centers
            if center not in center_covered
        ]
        if not uncovered:
            break
        s = uncovered[int(rng.integers(len(uncovered)))]
        sy, sx = s

        yy = np.arange(height, dtype=np.int64)[:, None]
        xx = np.arange(width, dtype=np.int64)[None, :]
        distances = (yy - sy) ** 2 + (xx - sx) ** 2
        order = np.argsort(distances.ravel(), kind="stable")

        occupied = np.zeros((height, width), dtype=bool)
        selected: list[Tile] = []
        ignored = np.zeros((height, width), dtype=bool)

        for flat_index in order:
            y, x = divmod(int(flat_index), width)
            if ignored[y, x]:
                continue
            label = int(orientation_field[y, x])
            angle = np.pi / 2.0 * label / orientations
            py, px = tile_pixels(
                height,
                width,
                x,
                y,
                tile_size,
                angle,
            )
            if py.size == 0 or np.any(occupied[py, px]):
                continue
            occupied[py, px] = True
            ignored[py, px] = True
            center_covered.add((y, x))
            selected.append(Tile(
                center_x=x,
                center_y=y,
                orientation=label,
                average_colour=(0.0, 0.0, 0.0),
            ))

        if selected:
            layers.append(MosaicLayer(tuple(selected), occupied))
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
