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


def test_2007_stitching_mode_yields_disjoint_mostly_visible_tiles():
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[:, 20:, 2] = 200

    result = MosaicCuts(
        tile_size=8,
        orientations=8,
        seed=4,
        stitching="2007",
        placement="stitch",
        orientation_neighborhood="grid4",
    ).render(image)

    from mosaiccuts.tiles import get_tile_overlap_table

    areas = get_tile_overlap_table(8, 8).areas
    assert result.tiles
    occupied = np.zeros((40, 40), dtype=bool)
    for tile in result.tiles:
        angle = np.pi / 2.0 * tile.orientation / 8
        ys, xs = tile_pixels(40, 40, tile.center_x, tile.center_y, 8, angle)
        assert ys.size >= 0.5 * areas[tile.orientation]
        assert not np.any(occupied[ys, xs])
        occupied[ys, xs] = True


def test_variant_and_gradient_weight_are_aliases():
    import pytest

    # Remote-side names: variant="2007" also selects the layer pipeline.
    engine = MosaicCuts(tile_size=8, variant="2007", gradient_weight=1.0)
    assert engine.placement == "stitch"
    assert engine.stitching == engine.variant == "2007"
    assert engine.edge_weight == engine.gradient_weight == 1.0

    # Local defaults, whichever alias is used without a weight.
    assert MosaicCuts(tile_size=8, variant="2007").edge_weight == 0.015
    assert MosaicCuts(tile_size=8, stitching="2007", placement="stitch").edge_weight == 0.015
    assert MosaicCuts(tile_size=8).stitching == MosaicCuts(tile_size=8).variant == "2010"

    same = MosaicCuts(tile_size=8, stitching="2010", variant="2010", edge_weight=2.0, gradient_weight=2.0)
    assert same.stitching == "2010" and same.edge_weight == 2.0

    with pytest.raises(ValueError, match="aliases"):
        MosaicCuts(tile_size=8, stitching="2007", variant="2010")
    with pytest.raises(ValueError, match="aliases"):
        MosaicCuts(tile_size=8, edge_weight=1.0, gradient_weight=2.0)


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


def test_stitching_capture_and_gif():
    image = np.zeros((24, 24, 3), dtype=np.uint8)
    image[:, 12:, :] = 200
    result = MosaicCuts(
        tile_size=6,
        orientations=8,
        iterations=1,
        seed=3,
        max_iterations=4,
        placement="stitch",
    ).render(
        image,
        capture_expansions=True,
    )

    assert result.stitching_frames
    assert all(frame.shape == image.shape for frame in result.stitching_frames)

    with tempfile.TemporaryDirectory() as directory:
        gif_path = Path(directory) / "stitching.gif"
        result.save_stitching_gif(gif_path, duration_ms=20)
        assert gif_path.exists()
        assert gif_path.stat().st_size > 0


def test_unit_gradient_uses_unit_intensities():
    from mosaiccuts.image import unit_gradient

    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[:, 10:, :] = 255
    gradient = unit_gradient(image)

    assert gradient.dtype == np.float32
    assert float(gradient.min()) >= -100.0
    assert float(gradient.max()) <= 100.0


def test_disk_align_and_avoid_variations_are_comparable():
    import mosaiccuts.orientation as orientation

    size = 60
    yy, xx = np.mgrid[:size, :size]
    center = size // 2
    radius = 15
    disk = ((xx - center) ** 2 + (yy - center) ** 2 <= radius ** 2)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[disk] = 255

    from mosaiccuts.image import unit_gradient
    gradient = unit_gradient(image)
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
        avoid_variation.append(
            20.0 * float(gradient[py, px].mean()) * (12 * 12)
        )

    align_range = np.ptp(np.asarray(align_variation))
    avoid_range = np.ptp(np.asarray(avoid_variation))
    ratio = align_range / max(avoid_range, 1e-6)
    assert 0.01 <= ratio <= 100.0


def test_vertical_march_align_uses_nominal_area():
    import mosaiccuts.orientation as orientation

    size = 30
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:, size // 2 :, :] = 255
    tile_size = 10

    align = orientation.edge_alignment_score(
        image,
        center_x=size // 2,
        center_y=size // 2,
        angle=0.0,
        tile_size=tile_size,
    )

    assert align >= 0.0
    assert align <= np.sqrt(3.0) * (tile_size * tile_size / 2.0)


def test_unit_gradient_median_scales_with_nominal_area():
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    from mosaiccuts.image import unit_gradient
    gradient = unit_gradient(image)
    values8 = []
    values16 = []
    for y in range(8, 56, 8):
        for x in range(8, 56, 8):
            y8 = gradient[max(0, y - 4):min(64, y + 5),
                           max(0, x - 4):min(64, x + 5)]
            y16 = gradient[max(0, y - 8):min(64, y + 9),
                            max(0, x - 8):min(64, x + 9)]
            values8.append(float(y8.mean()) * 8 * 8)
            values16.append(float(y16.mean()) * 16 * 16)
    ratio = np.median(values16) / max(np.median(values8), 1e-6)
    assert 3.5 <= ratio <= 4.5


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
    result, tiles, _, _ = engine._pack(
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


def test_pipeline_respects_max_layers(monkeypatch):
    import mosaiccuts.pipeline as pipeline_module

    captured_layers = []
    real_gen = pipeline_module.generate_mosaic_layers

    def spy_gen(*args, **kwargs):
        res = real_gen(*args, **kwargs)
        captured_layers.append(res)
        return res

    monkeypatch.setattr(pipeline_module, "generate_mosaic_layers", spy_gen)

    image = np.zeros((24, 24, 3), dtype=np.uint8)
    engine = MosaicCuts(
        tile_size=6,
        orientations=8,
        seed=3,
        iterations=1,
        max_layers=3,
        placement="stitch",
    )
    engine.render(image)

    assert len(captured_layers) == 1
    assert len(captured_layers[0]) == 3


def test_pack_reports_layer_and_stitching_progress():
    image = np.zeros((32, 32, 3), dtype=np.float32)
    image[:, 16:] = 255.0
    engine = MosaicCuts(
        tile_size=6,
        orientations=8,
        seed=3,
        max_iterations=7,
        placement="stitch",
        min_tile_visibility=0.0,
    )
    field = np.zeros((32, 32), dtype=np.int64)
    events: list[tuple[str, int, int, str]] = []
    engine._pack(
        image,
        field,
        progress_callback=lambda *event: events.append(event),
    )

    layers = [event for event in events if event[0] == "layers"]
    stitching = [event for event in events if event[0] == "stitching"]
    assert layers and layers[-1][1] == layers[-1][2] == 32 * 32
    assert stitching and all(event[2] == 7 for event in stitching)
    assert stitching[-1][1] == 7
    assert [event[1] for event in stitching] == sorted(
        event[1] for event in stitching
    )
