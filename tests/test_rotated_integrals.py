import numpy as np
from scipy import ndimage

from mosaiccuts.rotated_integrals import (
    RotatedIntegralTables,
    compute_data_costs_sat,
)
from mosaiccuts.tiles import tile_pixels


def test_rotated_integral_tables_are_bounded():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[:, 10:, :] = 255
    tables = RotatedIntegralTables(image, orientations=8)

    contrast = tables.region_contrast(
        center_x=6,
        center_y=10,
        label=0,
        tile_size=8,
    )

    nominal_area = 8 * 8 / 2.0
    assert 0.0 <= contrast <= np.sqrt(3.0) * nominal_area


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


def test_rotated_integral_avoidance_within_five_percent():
    height, width = 48, 48
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    yy, xx = np.mgrid[:height, :width]
    # Smooth gradient bowl
    gradient = (10.0 + 0.02 * (xx - cx) ** 2 + 0.02 * (yy - cy) ** 2).astype(
        np.float64
    )

    tile_size = 8
    orientations = 16
    tables = RotatedIntegralTables(gradient, orientations=orientations)

    for label in range(orientations):
        angle = tables.angles[label]
        for tx, ty in [(24, 24), (20, 24), (24, 20), (28, 28)]:
            sat_mean = tables.tile_mean(tx, ty, label, tile_size)
            py, px = tile_pixels(height, width, tx, ty, tile_size, angle)
            brute_mean = float(gradient[py, px].mean())

            rel_err = abs(sat_mean - brute_mean) / brute_mean
            assert rel_err <= 0.05, (
                f"Validation failed at angle {np.degrees(angle)}: "
                f"rel_err={rel_err:.4f} > 0.05"
            )


def test_compute_data_costs_sat_matches_uniform():
    image = np.full((20, 20, 3), 127, dtype=np.uint8)
    gradient = np.ones((20, 20), dtype=np.float32)
    costs = compute_data_costs_sat(
        image,
        gradient,
        tile_size=8,
        orientations=4,
        alignment_weight=-50.0,
        avoidance_weight=20.0,
    )

    assert costs.shape == (20, 20, 4)
    expected = 20.0 * 1.0 * (8 * 8)
    np.testing.assert_allclose(costs[10, 10], expected, rtol=1e-5)
