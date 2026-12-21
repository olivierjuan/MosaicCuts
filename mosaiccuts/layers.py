from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tiles import Tile, get_tile_overlap_table, tile_pixels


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
    seed_from_uncovered: bool = True,
) -> list[MosaicLayer]:
    rng = np.random.default_rng(seed)
    centers = [(y, x) for y in range(height) for x in range(width)]
    center_covered: set[tuple[int, int]] = set()
    layers: list[MosaicLayer] = []
    max_layers = max_layers if max_layers is not None else height * width

    overlap_table = get_tile_overlap_table(tile_size, orientations)
    cell_size = int(np.ceil(np.sqrt(2.0) * tile_size))
    grid_h = (height + cell_size - 1) // cell_size
    grid_w = (width + cell_size - 1) // cell_size

    while len(center_covered) < height * width:
        uncovered = [
            center
            for center in centers
            if center not in center_covered
        ]
        if not uncovered:
            break
        if seed_from_uncovered:
            s = uncovered[int(rng.integers(len(uncovered)))]
        else:
            s = centers[int(rng.integers(len(centers)))]
        sy, sx = s

        yy = np.arange(height, dtype=np.int64)[:, None]
        xx = np.arange(width, dtype=np.int64)[None, :]
        distances = (yy - sy) ** 2 + (xx - sx) ** 2
        order = np.argsort(distances.ravel(), kind="stable")

        occupied = np.zeros((height, width), dtype=bool)
        selected: list[Tile] = []
        ignored = np.zeros((height, width), dtype=bool)
        grid: list[list[list[tuple[int, int, int]]]] = [
            [[] for _ in range(grid_w)] for _ in range(grid_h)
        ]

        for flat_index in order:
            y, x = divmod(int(flat_index), width)
            if ignored[y, x]:
                continue
            label = int(orientation_field[y, x])

            gx = x // cell_size
            gy = y // cell_size
            has_overlap = False
            for cy in range(max(0, gy - 1), min(grid_h, gy + 2)):
                for cx in range(max(0, gx - 1), min(grid_w, gx + 2)):
                    for px_c, py_c, plabel in grid[cy][cx]:
                        if overlap_table.overlaps(
                            px_c - x, py_c - y, label, plabel
                        ):
                            has_overlap = True
                            break
                    if has_overlap:
                        break
                if has_overlap:
                    break
            if has_overlap:
                continue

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
            grid[gy][gx].append((x, y, label))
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
