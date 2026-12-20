import numpy as np

from mosaiccuts.tiles import tile_pixels
from mosaiccuts.orientation import edge_alignment_score


def test_square_rasterization_is_symmetric_at_zero_angle():
    height, width = 20, 20
    ys, xs = tile_pixels(height, width, 10, 10, 8, 0.0)
    ys2, xs2 = tile_pixels(height, width, 10, 10, 8, np.pi / 2.0)

    assert ys.size == xs.size
    assert ys.size == ys2.size


def test_tile_pixels_are_inside_image():
    ys, xs = tile_pixels(12, 12, 0, 0, 8, np.pi / 4.0)

    assert ys.size > 0
    assert np.all((ys >= 0) & (ys < 12))
    assert np.all((xs >= 0) & (xs < 12))


def test_oriented_region_alignment_is_bounded():
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    image[:, 6:, :] = 255
    score = edge_alignment_score(image, 6, 6, 0.0, 8)

    assert 0.0 <= score <= 1.0
