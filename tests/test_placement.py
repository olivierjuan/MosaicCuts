import numpy as np
import pytest

from mosaiccuts import MosaicCuts
from mosaiccuts.energy import mosaic_energy
from mosaiccuts.image import unit_gradient
from mosaiccuts.orientation import build_orientation_field, compute_data_costs
from mosaiccuts.placement import place_tiles
from mosaiccuts.tiles import Tile

TILE, LABELS, SMOOTH = 6, 8, 20.0


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(3)
    image = np.zeros((24, 28, 3), dtype=np.float32)
    image[:, 12:, 0] = 220.0
    image[8:18, 4:20, 2] = 180.0
    image += rng.normal(0.0, 8.0, image.shape).astype(np.float32)
    image = np.clip(image, 0.0, 255.0)
    gradient = unit_gradient(image)
    costs = compute_data_costs(image, gradient, TILE, LABELS, -50.0, 20.0)
    field = build_orientation_field(
        image, gradient, TILE, LABELS, -50.0, 20.0, SMOOTH, -1,
        data_costs=costs, orientation_neighborhood="grid4",
    )
    return image, costs, field


def _energy(costs, xs, ys, labels, gap_weight):
    tiles = [
        Tile(int(x), int(y), int(label), (0.0, 0.0, 0.0))
        for x, y, label in zip(xs, ys, labels)
    ]
    return mosaic_energy(tiles, costs, TILE, LABELS, SMOOTH, gap_weight=gap_weight)


@pytest.mark.parametrize("gap_weight", [1.0, 300.0])
def test_reported_energy_is_the_mosaic_energy(scene, gap_weight):
    _, costs, field = scene
    energies = []
    xs, ys, labels = place_tiles(
        field, costs, TILE, LABELS, SMOOTH, gap_weight=gap_weight,
        window=12, callback=lambda *args: energies.append(args[3]),
    )
    assert len(xs) > 0
    # Finite: no two tiles overlap, outside the image included.
    assert energies[-1] == pytest.approx(
        _energy(costs, xs, ys, labels, gap_weight), rel=1e-9, abs=1e-6
    )


def test_single_window_is_optimal_and_beats_stitching(scene):
    image, costs, field = scene
    gap_weight = 300.0
    # One window holds every candidate: the solve is exact.
    xs, ys, labels = place_tiles(
        field, costs, TILE, LABELS, SMOOTH, gap_weight=gap_weight,
        window=64, time_limit=60.0,
    )
    exact = _energy(costs, xs, ys, labels, gap_weight)
    stitched = MosaicCuts(
        tile_size=TILE, orientations=LABELS, smoothness_weight=SMOOTH,
        gap_weight=gap_weight, placement="stitch", seed=1,
    )._stitch(field, costs, unit_gradient(image), None, None)
    assert exact <= _energy(costs, *stitched, gap_weight) + 1e-6


def test_orientation_slack_bounds_labels_and_helps(scene):
    _, costs, field = scene
    gap_weight = 300.0
    # One sweep of one window: the fixed solve is exact, the joint one
    # may time out but starts from the fixed result, so is never worse.
    fixed = place_tiles(
        field, costs, TILE, LABELS, SMOOTH, gap_weight=gap_weight,
        window=64, time_limit=20.0, max_sweeps=1,
    )
    xs, ys, labels = place_tiles(
        field, costs, TILE, LABELS, SMOOTH, gap_weight=gap_weight,
        orientation_slack=1, window=64, time_limit=20.0, max_sweeps=1,
    )
    shift = (labels - field[ys, xs]) % LABELS
    assert np.all((shift == 0) | (shift == 1) | (shift == LABELS - 1))
    assert _energy(costs, xs, ys, labels, gap_weight) <= _energy(
        costs, *fixed, gap_weight
    ) + 1e-6


def test_lns_rejects_2007_energy_and_small_windows():
    with pytest.raises(ValueError):
        MosaicCuts(tile_size=6, stitching="2007")
    with pytest.raises(ValueError):
        MosaicCuts(tile_size=6, lns_window=8)
