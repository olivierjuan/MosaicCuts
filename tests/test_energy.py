import numpy as np

from mosaiccuts.energy import mosaic_energy
from mosaiccuts.tiles import Tile


def test_mosaic_energy_is_infinite_when_tiles_overlap():
    data_costs = np.zeros((20, 20, 32), dtype=np.float32)
    first = Tile(8, 8, 0, (0.0, 0.0, 0.0))
    second = Tile(9, 8, 16, (0.0, 0.0, 0.0))

    energy = mosaic_energy(
        (first, second),
        data_costs,
        tile_size=8,
        orientations=32,
        smoothness_weight=20.0,
    )

    assert np.isinf(energy)


def test_mosaic_energy_ignores_distant_pairwise_term():
    data_costs = np.zeros((60, 60, 32), dtype=np.float32)
    first = Tile(10, 10, 0, (0.0, 0.0, 0.0))
    second = Tile(50, 50, 16, (0.0, 0.0, 0.0))

    energy = mosaic_energy(
        (first, second),
        data_costs,
        tile_size=8,
        orientations=32,
        smoothness_weight=20.0,
    )

    assert energy == -2.0


def test_mosaic_energy_pairwise_half_turn_is_quarter_pi():
    data_costs = np.zeros((40, 40, 32), dtype=np.float32)
    first = Tile(10, 10, 0, (0.0, 0.0, 0.0))
    second = Tile(20, 10, 16, (0.0, 0.0, 0.0))

    energy = mosaic_energy(
        (first, second),
        data_costs,
        tile_size=8,
        orientations=32,
        smoothness_weight=20.0,
    )

    assert np.isclose(energy, -2.0 + 20.0 * np.pi / 4.0)
