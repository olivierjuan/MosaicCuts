import numpy as np
from pathlib import Path
import tempfile

from mosaiccuts import MosaicCuts
from mosaiccuts.tiles import tile_pixels
from mosaiccuts.visibility import OVERLAP_PENALTY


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


def test_mosaic_reproduces_with_same_seed():
    image = np.full((32, 32, 3), 127, dtype=np.uint8)
    first = MosaicCuts(tile_size=6, orientations=8, seed=5).render(image)
    second = MosaicCuts(tile_size=6, orientations=8, seed=5).render(image)

    assert np.array_equal(first.image, second.image)
    assert np.array_equal(first.orientation_field, second.orientation_field)


def test_direct_visibility_mode_has_no_overlap():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[8:24, 8:24] = 200
    result = MosaicCuts(
        tile_size=6,
        orientations=8,
        seed=3,
        packing_method="direct",
    ).render(image)

    occupied = np.zeros((32, 32), dtype=bool)
    for tile in result.tiles:
        angle = np.pi / 2.0 * tile.orientation / 8
        py, px = tile_pixels(32, 32, tile.center_x, tile.center_y, 6, angle)
        assert not np.any(occupied[py, px])
        occupied[py, px] = True


def test_layers_and_direct_modes_have_valid_results():
    image = np.full((32, 32, 3), 127, dtype=np.uint8)
    image[:, 16:, :] = (127, 180, 220)

    for method in ("layers", "direct"):
        result = MosaicCuts(
            tile_size=6,
            orientations=8,
            seed=11,
            packing_method=method,
        ).render(image)

        assert result.image.shape == image.shape
        assert result.orientation_field.shape == image.shape[:2]
        assert result.tiles

        occupied = np.zeros((32, 32), dtype=bool)
        for tile in result.tiles:
            angle = np.pi / 2.0 * tile.orientation / 8
            py, px = tile_pixels(
                32,
                32,
                tile.center_x,
                tile.center_y,
                6,
                angle,
            )
            assert not np.any(occupied[py, px])
            occupied[py, px] = True


def test_expansion_capture_and_gif():
    image = np.zeros((24, 24, 3), dtype=np.uint8)
    image[:, 12:, :] = 200
    result = MosaicCuts(
        tile_size=6,
        orientations=8,
        iterations=1,
        seed=3,
    ).render(
        image,
        capture_expansions=True,
    )

    assert result.expansion_frames
    assert all(frame.shape == image.shape for frame in result.expansion_frames)

    with tempfile.TemporaryDirectory() as directory:
        gif_path = Path(directory) / "expansion.gif"
        result.save_expansion_gif(gif_path, duration_ms=20)
        assert gif_path.exists()
        assert gif_path.stat().st_size > 0


def test_overlap_penalty_dominates_unary_costs():
    assert OVERLAP_PENALTY > 1e9
