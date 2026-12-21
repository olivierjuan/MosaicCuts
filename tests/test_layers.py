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
    )

    centers = {
        (tile.center_y, tile.center_x)
        for layer in layers
        for tile in layer.tiles
    }
    assert len(centers) == 20 * 20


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
