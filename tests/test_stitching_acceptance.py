import numpy as np

from mosaiccuts.energy import mosaic_energy
from mosaiccuts.layers import MosaicLayer
from mosaiccuts.pipeline import MosaicCuts
from mosaiccuts.tiles import Tile


def test_mosaic_stitching_acceptance_uses_decreasing_energy():
    data_costs = np.zeros((32, 32, 16), dtype=np.float32)
    first = Tile(8, 8, 0, (0.0, 0.0, 0.0))
    better = Tile(20, 20, 0, (0.0, 0.0, 0.0))

    current_energy = mosaic_energy(
        (first,),
        data_costs,
        tile_size=8,
        orientations=16,
        smoothness_weight=20.0,
        gap_weight=1.0,
    )
    candidate = (first, better)
    candidate_energy = mosaic_energy(
        candidate,
        data_costs,
        tile_size=8,
        orientations=16,
        smoothness_weight=20.0,
        gap_weight=1.0,
    )

    assert candidate_energy == current_energy - 1.0


def test_max_iterations_counts_stitchings_not_passes(monkeypatch):
    import mosaiccuts.pipeline as pipeline_module

    image = np.zeros((20, 20, 3), dtype=np.uint8)
    field = np.zeros((20, 20), dtype=np.int32)
    occupied = np.zeros((20, 20), dtype=bool)
    layers = [
        MosaicLayer((Tile(4, 4, 0, (0.0, 0.0, 0.0)),), occupied),
        MosaicLayer((Tile(8, 8, 0, (0.0, 0.0, 0.0)),), occupied),
        MosaicLayer((Tile(12, 12, 0, (0.0, 0.0, 0.0)),), occupied),
    ]
    calls = []
    energy_calls = []

    monkeypatch.setattr(
        pipeline_module,
        "generate_mosaic_layers",
        lambda *args, **kwargs: layers,
    )
    monkeypatch.setattr(
        pipeline_module,
        "compute_data_costs",
        lambda *args, **kwargs: np.zeros((20, 20, 16), dtype=np.float32),
    )
    monkeypatch.setattr(
        pipeline_module,
        "mosaic_energy",
        lambda tiles, *args, **kwargs: energy_calls.append(tiles) or 0.0,
    )

    def fake_stitch(current, incoming, *args, **kwargs):
        calls.append(incoming)
        return incoming

    monkeypatch.setattr(pipeline_module, "stitch_mosaic_layers", fake_stitch)

    engine = MosaicCuts(
        tile_size=4,
        orientations=16,
        seed=1,
        max_iterations=2,
        placement="stitch",
        variant="2010",
    )
    engine._pack(image, field)

    assert len(calls) == 2
    assert len(energy_calls) == 3


def test_stitch_callback_reports_passes_and_current_energy(monkeypatch):
    import mosaiccuts.pipeline as pipeline_module

    image = np.zeros((20, 20, 3), dtype=np.uint8)
    field = np.zeros((20, 20), dtype=np.int32)
    occupied = np.zeros((20, 20), dtype=bool)
    layers = [
        MosaicLayer((Tile(4, 4, 0, (0.0, 0.0, 0.0)),), occupied),
        MosaicLayer((Tile(12, 12, 0, (0.0, 0.0, 0.0)),), occupied),
    ]
    monkeypatch.setattr(
        pipeline_module,
        "generate_mosaic_layers",
        lambda *args, **kwargs: layers,
    )

    def fake_stitch(vc, vi, *args, **kwargs):
        return MosaicLayer(tuple(dict.fromkeys(vc.tiles + vi.tiles)), occupied)

    monkeypatch.setattr(pipeline_module, "stitch_mosaic_layers", fake_stitch)
    monkeypatch.setattr(
        pipeline_module,
        "mosaic_energy",
        lambda tiles, *args, **kwargs: -float(len(tiles)),
    )
    calls = []
    engine = MosaicCuts(
        tile_size=4, orientations=16, seed=1, placement="stitch"
    )
    engine._pack(
        image,
        field,
        np.zeros((20, 20, 16), dtype=np.float32),
        stitch_callback=lambda *args: calls.append(args),
    )

    # Pass 1 merges the two layers (energy -2); pass 2 finds nothing
    # better and ends the loop. Attempt 0 opens each pass.
    assert [call[0] for call in calls] == [0, 0, 0, 1, 1, 1]
    assert [call[1] for call in calls] == [0, 1, 2, 0, 1, 2]
    assert all(call[2] == 2 for call in calls)
    assert calls[3][3] == -2.0 and calls[-1][3] == -2.0
    assert calls[2][4] == 1 and calls[-1][4] == 0


def test_gap_weight_is_configurable():
    engine = MosaicCuts(
        tile_size=8,
        gap_weight=3.5,
    )
    assert engine.gap_weight == 3.5


def test_gap_weight_defaults_to_paper_literal():
    # Paper Eq. (4)/(15): gap coefficient is 1.0. The engine must
    # use it by default, not an image-dependent rescaling.
    engine = MosaicCuts(tile_size=4, orientations=16, seed=1)
    assert engine.gap_weight == 1.0


def test_stitch_loop_accepts_only_strictly_lower_energy(monkeypatch):
    import mosaiccuts.pipeline as pipeline_module

    image = np.zeros((20, 20, 3), dtype=np.uint8)
    field = np.zeros((20, 20), dtype=np.int32)
    occupied = np.zeros((20, 20), dtype=bool)
    current = MosaicLayer(
        (Tile(4, 4, 0, (0.0, 0.0, 0.0)),),
        occupied,
    )
    incoming = MosaicLayer(
        (
            Tile(8, 8, 0, (0.0, 0.0, 0.0)),
            Tile(12, 12, 0, (0.0, 0.0, 0.0)),
        ),
        occupied,
    )
    calls = []

    monkeypatch.setattr(
        pipeline_module,
        "generate_mosaic_layers",
        lambda *args, **kwargs: [current, incoming],
    )
    monkeypatch.setattr(
        pipeline_module,
        "compute_data_costs",
        lambda *args, **kwargs: np.zeros((20, 20, 16), dtype=np.float32),
    )

    def energy(tiles, *args, **kwargs):
        return -float(len(tiles))

    monkeypatch.setattr(pipeline_module, "mosaic_energy", energy)

    def fake_stitch(vc, vi, *args, **kwargs):
        calls.append((vc, vi))
        return MosaicLayer(
            tuple(list(vc.tiles) + list(vi.tiles)),
            occupied,
        )

    monkeypatch.setattr(pipeline_module, "stitch_mosaic_layers", fake_stitch)

    engine = MosaicCuts(
        tile_size=4,
        orientations=16,
        seed=1,
        max_iterations=3,
        placement="stitch",
        variant="2010",
    )
    _, tiles, _, _ = engine._pack(image, field)

    assert calls
    assert len(tiles) >= 2
