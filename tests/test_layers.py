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
