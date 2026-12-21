import numpy as np

from mosaiccuts.energy import mosaic_energy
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
