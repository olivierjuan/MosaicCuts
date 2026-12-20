import numpy as np

from mosaiccuts.layers import MosaicLayer
from mosaiccuts.stitching import stitch_mosaic_layers
from mosaiccuts.tiles import Tile


def test_stitching_returns_non_overlapping_current_and_incoming_tiles():
    first = Tile(8, 8, 0, (0.0, 0.0, 0.0))
    second = Tile(12, 8, 0, (255.0, 255.0, 255.0))
    occupied = np.zeros((24, 24), dtype=bool)
    incoming_occupied = occupied.copy()

    layer_a = MosaicLayer((first,), occupied)
    layer_b = MosaicLayer((second,), incoming_occupied)
    gradient = np.zeros((24, 24), dtype=np.float32)

    result = stitch_mosaic_layers(
        layer_a,
        layer_b,
        24,
        24,
        tile_size=8,
        orientations=16,
        gradient=gradient,
    )

    coverage = np.zeros((24, 24), dtype=np.uint16)
    for tile in result.tiles:
        py = np.arange(max(0, tile.center_y - 4),
                       min(24, tile.center_y + 5))
        px = np.arange(max(0, tile.center_x - 4),
                       min(24, tile.center_x + 5))
        coverage[np.ix_(py, px)] += 1

    assert np.all(coverage <= 1)
