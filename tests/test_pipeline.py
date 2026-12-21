import numpy as np
from pathlib import Path
import tempfile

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


def test_mosaic_reproduces_with_same_seed():
    image = np.full((32, 32, 3), 127, dtype=np.uint8)
    first = MosaicCuts(tile_size=6, orientations=8, seed=5).render(image)
    second = MosaicCuts(tile_size=6, orientations=8, seed=5).render(image)

    assert np.array_equal(first.image, second.image)
    assert np.array_equal(first.orientation_field, second.orientation_field)


def test_layer_mode_has_valid_result():
    image = np.full((32, 32, 3), 127, dtype=np.uint8)
    image[:, 16:, :] = (127, 180, 220)

    result = MosaicCuts(
        tile_size=6,
        orientations=8,
        seed=11,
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


def test_normalized_gradient_is_between_zero_and_one():
    from mosaiccuts.image import normalized_gradient

    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[:, 10:, :] = 255
    gradient = normalized_gradient(image)

    assert gradient.dtype == np.float32
    assert float(gradient.min()) >= 0.0
    assert float(gradient.max()) <= 1.0


def test_disk_align_and_avoid_variations_are_comparable():
    import mosaiccuts.orientation as orientation

    size = 60
    yy, xx = np.mgrid[:size, :size]
    center = size // 2
    radius = 15
    disk = ((xx - center) ** 2 + (yy - center) ** 2 <= radius ** 2)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[disk] = 255

    from mosaiccuts.image import normalized_gradient
    gradient = normalized_gradient(image)
    costs = orientation.compute_data_costs(
        image,
        gradient,
        tile_size=12,
        orientations=32,
        alignment_weight=-50.0,
        avoidance_weight=20.0,
    )

    align_variation = []
    avoid_variation = []
    from mosaiccuts.tiles import tile_pixels
    border_x = center + 12
    border_y = center
    for label in range(32):
        angle = np.pi / 2.0 * label / 32
        alignment = orientation.edge_alignment_score(
            image,
            border_x,
            border_y,
            angle,
            12,
        )
        align_variation.append(-50.0 * alignment)
        py, px = tile_pixels(
            size,
            size,
            border_x,
            border_y,
            12,
            angle,
        )
        avoid_variation.append(20.0 * float(gradient[py, px].mean()))

    align_range = np.ptp(np.asarray(align_variation))
    avoid_range = np.ptp(np.asarray(avoid_variation))
    ratio = align_range / max(avoid_range, 1e-6)
    assert 0.01 <= ratio <= 100.0


def test_grout_colour_is_used_when_no_tiles_exist(monkeypatch):
    image = np.full((12, 12, 3), 255, dtype=np.uint8)
    import mosaiccuts.pipeline as pipeline_module
    monkeypatch.setattr(
        pipeline_module,
        "generate_mosaic_layers",
        lambda *args, **kwargs: [],
    )
    engine = MosaicCuts(
        tile_size=100,
        grout_colour=(40, 40, 40),
    )
    result, tiles = engine._pack(
        image,
        np.zeros((12, 12), dtype=np.int32),
    )

    np.testing.assert_array_equal(
        result,
        np.full((12, 12, 3), 40, dtype=np.float32),
    )
    assert tiles == ()


def test_render_computes_data_costs_once(monkeypatch):
    import mosaiccuts.pipeline as pipeline_module

    calls = []
    real_compute = pipeline_module.compute_data_costs

    def counting_compute(*args, **kwargs):
        calls.append(None)
        return real_compute(*args, **kwargs)

    monkeypatch.setattr(
        pipeline_module,
        "compute_data_costs",
        counting_compute,
    )

    image = np.zeros((20, 20, 3), dtype=np.uint8)
    engine = MosaicCuts(
        tile_size=6,
        orientations=8,
        seed=3,
        iterations=1,
    )
    engine.render(image)

    assert len(calls) == 1
