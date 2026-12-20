import numpy as np

from mosaiccuts.rotated_integrals import RotatedIntegralTables


def test_rotated_integral_tables_are_bounded():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[:, 10:, :] = 255
    tables = RotatedIntegralTables(image, orientations=8)

    contrast = tables.region_contrast(
        center_x=10,
        center_y=10,
        label=0,
        tile_size=8,
    )

    assert 0.0 <= contrast <= 1.0


def test_rotated_integral_uniform_image_has_zero_contrast():
    image = np.full((20, 20, 3), 127, dtype=np.uint8)
    tables = RotatedIntegralTables(image, orientations=8)

    contrast = tables.region_contrast(
        center_x=10,
        center_y=10,
        label=4,
        tile_size=8,
    )

    assert contrast < 1e-6
