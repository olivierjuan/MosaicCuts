import numpy as np

from mosaiccuts import MosaicCuts
from mosaiccuts.tiles import tile_pixels


def test_synthetic_mosaic_has_no_overlap_and_valid_orientation():
    image = np.zeros((48, 48, 3), dtype=np.uint8)
    image[:, 24:, 0] = 220

    engine = MosaicCuts(tile_size=8, orientations=16, seed=7)
    result = engine.render(image)

    occupied = np.zeros((48, 48), dtype=bool)
    for tile in result.tiles:
        angle = np.pi / 2.0 * tile.orientation / 16
        ys, xs = tile_pixels(48, 48, tile.center_x, tile.center_y, 8, angle)
        assert np.all((ys >= 0) & (ys < 48))
        assert np.all((xs >= 0) & (xs < 48))
        assert not np.any(occupied[ys, xs])
        occupied[ys, xs] = True

    assert result.image.shape == image.shape
    assert result.orientation_field.shape == image.shape[:2]
    assert result.tiles
