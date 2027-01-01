import numpy as np

from mosaiccuts.layers import MosaicLayer
from mosaiccuts.stitching import stitch_mosaic_layers
from mosaiccuts.tiles import Tile, tile_pixels


def test_stitching_overlapping_tiles_are_never_both_kept():
    first = Tile(8, 8, 0, (0.0, 0.0, 0.0))
    second = Tile(9, 8, 0, (255.0, 255.0, 255.0))
    occupied = np.zeros((24, 24), dtype=bool)
    incoming_occupied = occupied.copy()

    layer_a = MosaicLayer((first,), occupied)
    layer_b = MosaicLayer((second,), incoming_occupied)
    data_costs = np.zeros((24, 24, 16), dtype=np.float32)
    data_costs[8, 8, 0] = 0.0
    data_costs[8, 9, 0] = 100.0

    result = stitch_mosaic_layers(
        layer_a,
        layer_b,
        24,
        24,
        tile_size=8,
        orientations=16,
        data_costs=data_costs,
        gap_weight=1.0,
        smoothness_weight=20.0,
    )

    coverage = np.zeros((24, 24), dtype=np.uint16)
    for tile in result.tiles:
        py = np.arange(max(0, tile.center_y - 4),
                       min(24, tile.center_y + 5))
        px = np.arange(max(0, tile.center_x - 4),
                       min(24, tile.center_x + 5))
        coverage[np.ix_(py, px)] += 1

    assert np.all(coverage <= 1)


def test_stitching_conflict_keeps_lower_data_cost_tile():
    current_tile = Tile(8, 8, 0, (0.0, 0.0, 0.0))
    incoming_tile = Tile(9, 8, 0, (255.0, 255.0, 255.0))
    occupied = np.zeros((24, 24), dtype=bool)
    data_costs = np.zeros((24, 24, 16), dtype=np.float32)
    data_costs[8, 8, 0] = -10.0
    data_costs[8, 9, 0] = 100.0

    result = stitch_mosaic_layers(
        MosaicLayer((current_tile,), occupied),
        MosaicLayer((incoming_tile,), occupied.copy()),
        24,
        24,
        tile_size=8,
        orientations=16,
        data_costs=data_costs,
    )

    keys = {(tile.center_x, tile.center_y) for tile in result.tiles}
    assert (8, 8) in keys
    assert (9, 8) not in keys


def test_stitching_isolated_incoming_is_kept_only_when_data_cost_is_low():
    current_tile = Tile(8, 8, 0, (0.0, 0.0, 0.0))
    low_tile = Tile(22, 22, 0, (0.0, 0.0, 0.0))
    high_tile = Tile(22, 22, 0, (255.0, 255.0, 255.0))
    occupied = np.zeros((32, 32), dtype=bool)

    low_costs = np.zeros((32, 32, 16), dtype=np.float32)
    low_costs[22, 22, 0] = -5.0
    low_result = stitch_mosaic_layers(
        MosaicLayer((current_tile,), occupied),
        MosaicLayer((low_tile,), occupied.copy()),
        32,
        32,
        tile_size=8,
        orientations=16,
        data_costs=low_costs,
        gap_weight=1.0,
    )

    high_costs = np.zeros((32, 32, 16), dtype=np.float32)
    high_costs[22, 22, 0] = 5.0
    high_result = stitch_mosaic_layers(
        MosaicLayer((current_tile,), occupied),
        MosaicLayer((high_tile,), occupied.copy()),
        32,
        32,
        tile_size=8,
        orientations=16,
        data_costs=high_costs,
        gap_weight=1.0,
    )

    assert low_tile in low_result.tiles
    assert high_tile not in high_result.tiles


def test_stitching_result_uses_only_current_or_incoming_tiles():
    current_tile = Tile(8, 8, 0, (0.0, 0.0, 0.0))
    incoming_tile = Tile(20, 20, 1, (255.0, 255.0, 255.0))
    occupied = np.zeros((32, 32), dtype=bool)
    data_costs = np.zeros((32, 32, 16), dtype=np.float32)

    result = stitch_mosaic_layers(
        MosaicLayer((current_tile,), occupied),
        MosaicLayer((incoming_tile,), occupied.copy()),
        32,
        32,
        tile_size=8,
        orientations=16,
        data_costs=data_costs,
    )

    allowed = {current_tile, incoming_tile}
    assert all(tile in allowed for tile in result.tiles)


def _fig3_layers():
    # s in Mc covers columns [6, 14); r1, r2 in M cover [2, 10) and
    # [10, 18). Each r overlaps s on 4 columns; r1 and r2 are disjoint.
    occupied = np.zeros((24, 24), dtype=bool)
    s = Tile(10, 10, 0, (0.0, 0.0, 0.0))
    r1 = Tile(6, 10, 0, (0.0, 0.0, 0.0))
    r2 = Tile(14, 10, 0, (0.0, 0.0, 0.0))
    return (
        MosaicLayer((s,), occupied),
        MosaicLayer((r1, r2), occupied.copy()),
        s,
        r1,
        r2,
    )


def test_stitching_2007_minimises_gap_area():
    from mosaiccuts.stitching import stitch_mosaic_layers_2007

    current, incoming, s, r1, r2 = _fig3_layers()
    result = stitch_mosaic_layers_2007(
        current, incoming, 24, 24, 8, 16,
        gradient=np.zeros((24, 24), dtype=np.float32),
    )

    # Keeping s leaves 64 gap pixels; keeping r1 and r2 leaves none.
    assert set(result.tiles) == {r1, r2}


def test_stitching_2007_edge_term_can_drop_every_tile():
    from mosaiccuts.energy import gap_energy
    from mosaiccuts.stitching import stitch_mosaic_layers_2007

    current, incoming, s, r1, r2 = _fig3_layers()
    gradient = np.full((24, 24), 100.0, dtype=np.float32)
    result = stitch_mosaic_layers_2007(
        current, incoming, 24, 24, 8, 16, gradient=gradient,
    )

    # Each kept tile costs 0.015 * 100 * 64 = 96, more than its area:
    # the empty stitching (128 gap pixels) beats keeping s (96 + 64).
    assert result.tiles == ()
    union = 24 * 24
    assert gap_energy((), gradient, 8, 16) == union
    assert gap_energy((r1, r2), gradient, 8, 16) == union - 128 + 192
    assert gap_energy((s, r1), gradient, 8, 16) == float("inf")


def test_stitching_2007_is_optimal_by_brute_force():
    """The cut reaches the minimum of Eq. (12) over the two layers' tiles."""
    import itertools

    from mosaiccuts.energy import gap_energy_2007
    from mosaiccuts.stitching import stitch_mosaic_layers_2007

    rng = np.random.default_rng(11)
    for _ in range(12):
        height, width = 14, 16
        tile_size, orientations = int(rng.integers(4, 8)), int(rng.choice([2, 8]))
        weight = float(rng.choice([0.0, 1.0, 3.0]))
        gradient = rng.random((height, width)).astype(np.float32) * 4

        def layer(count, share):
            tiles, occupied = [], np.zeros((height, width), dtype=bool)
            for _ in range(count):
                if share and tiles and rng.random() < 0.4:
                    tile = tiles[int(rng.integers(len(tiles)))]
                else:
                    tile = Tile(
                        int(rng.integers(width)), int(rng.integers(height)),
                        int(rng.integers(orientations)), (0.0, 0.0, 0.0),
                    )
                py, px = tile_pixels(
                    height, width, tile.center_x, tile.center_y, tile_size,
                    np.pi / 2.0 * tile.orientation / orientations,
                )
                if py.size == 0 or np.any(occupied[py, px]):
                    continue
                occupied[py, px] = True
                tiles.append(tile)
            return MosaicLayer(tuple(tiles), occupied)

        current, incoming = layer(5, False), layer(5, True)
        result = stitch_mosaic_layers_2007(
            current, incoming, height, width, tile_size, orientations,
            gradient, gradient_weight=weight,
        )
        energy = gap_energy_2007(
            result.tiles, height, width, tile_size, orientations,
            gradient, weight,
        )
        assert np.isfinite(energy)
        assert len(set(result.tiles)) == len(result.tiles)

        keys = {(t.center_x, t.center_y, t.orientation) for t in current.tiles}
        incoming_only = [
            t for t in dict.fromkeys(incoming.tiles)
            if (t.center_x, t.center_y, t.orientation) not in keys
        ]
        best = np.inf
        for kept in itertools.product([False, True], repeat=10):
            subset = [t for t, k in zip(current.tiles, kept[:5]) if k]
            subset += [t for t, k in zip(incoming_only, kept[5:]) if k]
            best = min(best, gap_energy_2007(
                subset, height, width, tile_size, orientations,
                gradient, weight,
            ))
        assert energy <= best + 1e-6
