import numpy as np

from mosaiccuts.layers import generate_mosaic_layers, validate_no_overlap


def test_candidate_layers_do_not_overlap_internal_tiles():
    field = np.zeros((32, 32), dtype=np.int32)
    layers = generate_mosaic_layers(
        32,
        32,
        field,
        tile_size=8,
        orientations=16,
        seed=3,
        max_layers=8,
    )

    assert layers
    for layer in layers:
        assert validate_no_overlap(layer, 8, orientations=16)


def test_union_of_layer_centers_covers_all_pixels():
    field = np.zeros((20, 20), dtype=np.int32)
    layers = generate_mosaic_layers(
        20,
        20,
        field,
        tile_size=6,
        orientations=16,
        seed=3,
        min_visibility=0.0,
    )
    centers = {
        (tile.center_y, tile.center_x)
        for layer in layers
        for tile in layer.tiles
    }
    assert len(centers) == 20 * 20


def test_union_of_layer_centers_is_exactly_the_eligible_centres():
    from mosaiccuts.tiles import eligible_centres

    field = np.zeros((20, 20), dtype=np.int32)
    field[:, 10:] = 5
    layers = generate_mosaic_layers(
        20,
        20,
        field,
        tile_size=6,
        orientations=16,
        seed=3,
    )
    centers = {
        (tile.center_y, tile.center_x)
        for layer in layers
        for tile in layer.tiles
    }
    eligible = eligible_centres(field, 6, 16, 0.5)
    assert centers == set(zip(*np.nonzero(eligible)))
    assert (0, 0) not in centers


def test_uniform_first_layer_has_dense_tiling():
    field = np.zeros((32, 32), dtype=np.int32)
    layers = generate_mosaic_layers(
        32,
        32,
        field,
        tile_size=8,
        orientations=16,
        seed=5,
        max_layers=1,
    )

    assert layers
    coverage = float(layers[0].occupied[4:-4, 4:-4].sum())
    interior = float(layers[0].occupied[4:-4, 4:-4].size)
    assert coverage / interior >= 0.9


def test_candidate_layers_with_uniform_seed_from_all_pixels():
    field = np.zeros((24, 24), dtype=np.int32)
    layers = generate_mosaic_layers(
        24,
        24,
        field,
        tile_size=6,
        orientations=8,
        seed=12,
        max_layers=4,
        seed_from_uncovered=False,
    )
    assert len(layers) == 4
    for layer in layers:
        assert validate_no_overlap(layer, 6, orientations=8)


def test_layers_respect_overlap_table_even_outside_image():
    """Tiles of a layer never overlap, even in pixels outside the image.

    Stitching and ``mosaic_energy`` use ``TileOverlapTable``, which compares
    unclipped footprints; the layers must follow the same rule.
    """
    from itertools import combinations

    from mosaiccuts.tiles import get_tile_overlap_table

    rng = np.random.default_rng(4)
    height, width, tile_size, orientations = 18, 22, 6, 8
    field = rng.integers(0, orientations, size=(height, width))
    table = get_tile_overlap_table(tile_size, orientations)
    layers = generate_mosaic_layers(
        height, width, field, tile_size, orientations, seed=2
    )
    for layer in layers:
        for a, b in combinations(layer.tiles, 2):
            assert not table.overlaps(
                b.center_x - a.center_x,
                b.center_y - a.center_y,
                a.orientation,
                b.orientation,
            )
