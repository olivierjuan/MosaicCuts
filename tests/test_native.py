import numpy as np

from mosaiccuts import _native


def test_alpha_expansion_returns_one_label_per_site():
    unary = np.array(
        [[100, 0], [100, 0], [0, 100], [0, 100]],
        dtype=np.float32,
    )
    pairwise = np.array([[0, 10], [10, 0]], dtype=np.float32)
    neighbors = np.array([[0, 1], [1, 3], [0, 2], [2, 3]], dtype=np.int32)

    labels = _native.alpha_expansion(unary, pairwise, neighbors, 5)

    assert labels.shape == (4,)
    assert labels.dtype == np.int32


def test_binary_cut_returns_source_sink_labels():
    cut = _native.binary_cut(
        np.array([1.0, 5.0]),
        np.array([5.0, 1.0]),
        np.array([[0, 1]], dtype=np.int32),
        np.array([2.0]),
    )

    assert cut.tolist() == [0, 1]
