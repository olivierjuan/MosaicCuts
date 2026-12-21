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


def test_alpha_expansion_callback_reports_energy():
    unary = np.array(
        [[100, 0], [100, 0], [0, 100], [0, 100]],
        dtype=np.float32,
    )
    pairwise = np.array([[0, 10], [10, 0]], dtype=np.float32)
    neighbors = np.array([[0, 1], [1, 3], [0, 2], [2, 3]], dtype=np.int32)
    updates = []

    labels = _native.alpha_expansion_callback(
        unary,
        pairwise,
        neighbors,
        2,
        lambda pass_index, alpha, energy, changed:
        updates.append((pass_index, alpha, int(energy), bool(changed))),
    )

    assert labels.shape == (4,)
    assert updates
    assert all(len(update) == 4 for update in updates)


def test_alpha_expansion_capture_reports_label_frames():
    unary = np.array(
        [[100, 0], [100, 0], [0, 100], [0, 100]],
        dtype=np.float32,
    )
    pairwise = np.array([[0, 10], [10, 0]], dtype=np.float32)
    neighbors = np.array([[0, 1], [1, 3], [0, 2], [2, 3]], dtype=np.int32)
    frames = []

    labels = _native.alpha_expansion_capture(
        unary,
        pairwise,
        neighbors,
        2,
        lambda pass_index, alpha, energy, changed, frame:
        frames.append((pass_index, alpha, int(energy), bool(changed), frame.copy())),
    )

    assert labels.shape == (4,)
    assert frames
    assert all(frame.shape == (4,) for _, _, _, _, frame in frames)


def test_alpha_expansion_rejects_overflow_costs():
    unary = np.full((1, 2), 1e10, dtype=np.float32)
    pairwise = np.zeros((2, 2), dtype=np.float32)
    neighbors = np.empty((0, 2), dtype=np.int32)

    try:
        _native.alpha_expansion(unary, pairwise, neighbors, 1)
        assert False, "overflow should raise"
    except ValueError:
        pass


def test_binary_cut_directed_edge_prefers_nonpreferred_configuration():
    cut = _native.binary_cut(
        np.array([0.0, 3.0]),
        np.array([3.0, 0.0]),
        np.array([[0, 1]], dtype=np.int32),
        np.array([10.0]),
        np.array([0.0]),
    )

    assert cut.tolist() == [0, 0]


def test_binary_cut_directed_edge_reverses_orientation():
    cut = _native.binary_cut(
        np.array([0.0, 3.0]),
        np.array([3.0, 0.0]),
        np.array([[1, 0]], dtype=np.int32),
        np.array([10.0]),
        np.array([0.0]),
    )

    assert cut.tolist() == [0, 1]


def test_binary_cut_handles_negative_unary_cost():
    cut = _native.binary_cut(
        np.array([-5.0]),
        np.array([0.0]),
        np.empty((0, 2), dtype=np.int32),
        np.empty((0,), dtype=np.float64),
    )

    assert cut.tolist() == [0]
