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


def test_compute_data_costs_sat_matches_numba_interior():
    # Regression: the SAT path used 2*round(half)-wide boxes and black-filled
    # rotated borders, giving correlation ~0.16 with the Numba costs.
    # Centres at least tSize+4 from the border (outer B_i regions fully
    # in-image) must agree closely. Border handling is approximate:
    # both paths skip sides with no in-image samples.
    from mosaiccuts.orientation import compute_data_costs

    rng = np.random.default_rng(0)
    base = (rng.random((48, 48, 3)) * 255).astype(np.float32)
    smooth = np.stack(
        [ndimage.gaussian_filter(base[..., c], 2.0) for c in range(3)],
        axis=-1,
    )
    from mosaiccuts.image import unit_gradient

    gradient = unit_gradient(smooth)
    reference = compute_data_costs(
        smooth, gradient, 8, 16, -50.0, 20.0, method="numba"
    )
    sat = compute_data_costs(
        smooth, gradient, 8, 16, -50.0, 20.0, method="sat"
    )
    interior = (slice(12, -12), slice(12, -12))
    corr = np.corrcoef(reference[interior].ravel(), sat[interior].ravel())[0, 1]
    assert corr > 0.9
    assert float(np.max(np.abs(reference[interior] - sat[interior]))) < 100.0


def test_rotated_integral_asymmetric_blob_tile_mean():
    # Symmetric test fields cannot detect a rotation-sign error; an
    # off-centre blob's tile mean must vary with angle like brute force.
    yy, xx = np.mgrid[:48, :48]
    gradient = 10.0 + 50.0 * np.exp(-(((xx - 30) ** 2 + (yy - 24) ** 2) / 18.0))
    tables = RotatedIntegralTables(gradient, orientations=8)
    for label in range(8):
        py, px = tile_pixels(48, 48, 24, 24, 8, float(tables.angles[label]))
        brute = float(gradient[py, px].mean())
        assert abs(tables.tile_mean(24, 24, label, 8) - brute) / brute <= 0.10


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
    # Uniform image: alignment contrast is 0 everywhere. D_avoid is
    # the literal Eq. (7) sum, so label 0 costs exactly 20 * 8^2.
    assert costs[10, 10, 0] == 20.0 * 8 * 8
    # Rotated SAT boxes sample the resampled frame, so their pixel
    # counts differ from the brute-force tile by up to 3 pixels.
    for label in range(4):
        angle = np.pi / 2.0 * label / 4
        py, _ = tile_pixels(20, 20, 10, 10, 8, float(angle))
        assert abs(costs[10, 10, label] / 20.0 - py.size) <= 4


def test_data_costs_zero_on_flat_image_at_corners():
    # Regression: SAT and the pure-Python fallback used to contrast
    # against a black zero-fill for regions outside the image,
    # giving a large spurious alignment cost at corners. All three
    # paths (numba, sat, fallback) must give 0 on a flat image.
    from mosaiccuts.image import unit_gradient
    from mosaiccuts.orientation import (
        compute_data_costs,
        edge_alignment_score,
    )

    image = np.full((12, 12, 3), 200.0, dtype=np.float32)
    gradient = unit_gradient(image)
    for method in ("numba", "sat"):
        costs = compute_data_costs(
            image, gradient, 8, 4, -50.0, 20.0, method=method
        )
        assert costs[0, 0].tolist() == [0.0] * 4
        assert costs[6, 6].tolist() == [0.0] * 4
    assert edge_alignment_score(image, 0, 0, 0.0, 8) == 0.0
    assert edge_alignment_score(image, 6, 6, 0.0, 8) == 0.0
