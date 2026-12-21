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
        lambda tiles, *args, **kwargs: 0.0,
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
    )
    engine._pack(image, field)

    assert len(calls) == 2


def test_gap_weight_is_configurable():
    engine = MosaicCuts(
        tile_size=8,
        gap_weight=3.5,
    )
    assert engine.gap_weight == 3.5
