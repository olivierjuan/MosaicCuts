import numpy as np

from mosaiccuts.tiles import get_tile_overlap_table, tile_pixels
from mosaiccuts.orientation import (
    edge_alignment_score,
    _oriented_region_mean,
    build_pairwise_costs,
    build_orientation_neighbors,
)


def test_square_rasterization_is_symmetric_at_zero_angle():
    height, width = 20, 20
    ys, xs = tile_pixels(height, width, 10, 10, 8, 0.0)
    ys2, xs2 = tile_pixels(height, width, 10, 10, 8, np.pi / 2.0)

    assert ys.size == xs.size
    assert ys.size == ys2.size


def test_tile_count_is_tsize_squared_at_zero_angle():
    # Half-open tile [-half, half): exactly tSize^2 pixels, not
    # (tSize + 1)^2 as with inclusive bounds.
    ys, xs = tile_pixels(30, 30, 15, 15, 8, 0.0)
    assert ys.size == 8 * 8
    ys, xs = tile_pixels(30, 30, 15, 15, 30, 0.0)
    assert ys.size == 30 * 30


def test_tiles_at_tsize_distance_do_not_overlap():
    # With inclusive bounds, tiles centred tSize apart shared the
    # boundary pixel; half-open tiles tile the plane without overlap.
    table = get_tile_overlap_table(8, 32)
    assert table.overlaps(8, 0, 0, 0) is False
    assert table.overlaps(0, 8, 0, 0) is False
    assert table.overlaps(7, 0, 0, 0) is True


def test_tile_pixels_are_inside_image():
    ys, xs = tile_pixels(12, 12, 0, 0, 8, np.pi / 4.0)

    assert ys.size > 0
    assert np.all((ys >= 0) & (ys < 12))
    assert np.all((xs >= 0) & (xs < 12))


def test_oriented_region_alignment_is_bounded():
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    image[:, 6:, :] = 255
    score = edge_alignment_score(image, 6, 6, 0.0, 8)

    nominal_area = 8 * 8 / 2.0
    assert 0.0 <= score <= np.sqrt(3.0) * nominal_area


def test_oriented_region_mean_on_vertical_half_image():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[:, 10:, :] = 255

    inner = _oriented_region_mean(
        image,
        center_x=10,
        center_y=10,
        angle=0.0,
        u0=0.0,
        u1=4.0,
        v0=-4.0,
        v1=4.0,
    )
    outer = _oriented_region_mean(
        image,
        center_x=10,
        center_y=10,
        angle=0.0,
        u0=4.0,
        u1=8.0,
        v0=-4.0,
        v1=4.0,
    )

    assert inner.mean() > 0.0
    assert outer.mean() == 255.0


def test_oriented_regions_do_not_overlap_on_seam():
    tile_size = 8
    half = tile_size / 2.0
    # Figure 3: B strips are tSize/2 thick; half-open partition.
    thickness = tile_size / 2.0

    ys = np.arange(20)
    xs = np.arange(20)
    dy = ys[:, None] - 10
    dx = xs[None, :] - 10
    u = dx
    v = dy

    # Side 0: inner [0, half), outer [half, half + thickness)
    inner_mask = (u >= 0.0) & (u < half) & (v >= -half) & (v < half)
    outer_mask = (u >= half) & (u < half + thickness) & (v >= -half) & (v < half)
    assert not np.any(inner_mask & outer_mask)
    # Inner plus outer cover the strip without gaps.
    strip = (u >= 0.0) & (u < half + thickness) & (v >= -half) & (v < half)
    np.testing.assert_array_equal(strip, inner_mask | outer_mask)


def test_oriented_region_mean_is_translation_invariant():
    image = np.full((30, 30, 3), 127, dtype=np.uint8)

    at_left = _oriented_region_mean(
        image,
        center_x=8,
        center_y=15,
        angle=np.pi / 6.0,
        u0=-4.0,
        u1=4.0,
        v0=-4.0,
        v1=4.0,
    )
    at_right = _oriented_region_mean(
        image,
        center_x=22,
        center_y=15,
        angle=np.pi / 6.0,
        u0=-4.0,
        u1=4.0,
        v0=-4.0,
        v1=4.0,
    )

    np.testing.assert_allclose(at_left, at_right)
    np.testing.assert_allclose(at_left, [127.0, 127.0, 127.0])


def test_edge_alignment_score_detects_vertical_boundary():
    image = np.zeros((30, 30, 3), dtype=np.uint8)
    # Edge on the tile's right side (x = 20): R1 is black, B1 white.
    image[:, 20:, :] = 255

    vertical_score = edge_alignment_score(
        image,
        center_x=15,
        center_y=15,
        angle=0.0,
        tile_size=10,
    )
    assert vertical_score > 0.0


def test_edge_alignment_score_is_zero_on_uniform_image():
    image = np.full((30, 30, 3), 93, dtype=np.uint8)

    for angle in (0.0, np.pi / 8.0, np.pi / 4.0):
        score = edge_alignment_score(
            image,
            center_x=15,
            center_y=15,
            angle=angle,
            tile_size=10,
        )
        assert score == 0.0


def test_oriented_region_mean_handles_image_boundary():
    image = np.full((12, 12, 3), 127, dtype=np.uint8)

    mean = _oriented_region_mean(
        image,
        center_x=0,
        center_y=0,
        angle=0.0,
        u0=-5.0,
        u1=5.0,
        v0=-5.0,
        v1=5.0,
    )

    np.testing.assert_allclose(mean, [127.0, 127.0, 127.0])


def test_horizontal_boundary_alignment():
    image = np.zeros((30, 30, 3), dtype=np.uint8)
    image[15:, :, :] = 255

    horizontal_score = edge_alignment_score(
        image,
        center_x=15,
        center_y=15,
        angle=np.pi / 2.0,
        tile_size=10,
    )

    assert horizontal_score > 0.0


def test_pairwise_cost_matches_modular_angle_formula():
    orientations = 8
    pairwise = build_pairwise_costs(
        orientations,
        smoothness_weight=20.0,
    )

    step = np.pi / (2.0 * orientations)
    assert pairwise[0, 0] == 0.0
    assert np.isclose(pairwise[0, 1], 20.0 * step)
    assert np.isclose(pairwise[0, 4], 20.0 * (np.pi / 4.0))
    assert np.isclose(pairwise[0, 7], 20.0 * step)
    np.testing.assert_allclose(pairwise, pairwise.T)


def test_pairwise_cost_is_circular_for_angle_symmetry():
    pairwise = build_pairwise_costs(
        orientations=16,
        smoothness_weight=20.0,
    )

    for i in range(16):
        for j in range(16):
            delta = abs(i - j)
            angular = delta * np.pi / 32.0
            circular = min(angular, np.pi / 2.0 - angular)
            assert np.isclose(pairwise[i, j], 20.0 * circular)


def test_orientation_neighbors_follow_paper_distance():
    neighbors = build_orientation_neighbors(
        height=40,
        width=40,
        tile_size=10,
    )
    threshold = np.sqrt(2.0) * 10.0
    edges = set(map(tuple, neighbors.tolist()))
    center = 20 * 40 + 20

    assert (20 * 40 + 20, 20 * 40 + 21) in edges
    assert (20 * 40 + 20, 21 * 40 + 21) in edges

    for site0, site1 in edges:
        y0, x0 = divmod(site0, 40)
        y1, x1 = divmod(site1, 40)
        distance = np.hypot(y1 - y0, x1 - x0)
        assert distance <= threshold


def test_vectorized_orientation_neighbors_match_bruteforce():
    height, width, tile_size = 12, 12, 4
    threshold = np.sqrt(2.0) * tile_size
    old_neighbors = []
    for y in range(height):
        for x in range(width):
            site = y * width + x
            for other_y in range(height):
                for other_x in range(width):
                    if (other_y, other_x) <= (y, x):
                        continue
                    dy = other_y - y
                    dx = other_x - x
                    if dy * dy + dx * dx <= threshold * threshold:
                        old_neighbors.append((site, other_y * width + other_x))

    from mosaiccuts.orientation import build_orientation_neighbors
    new_neighbors = build_orientation_neighbors(height, width, tile_size)

    expected = np.asarray(sorted(old_neighbors), dtype=np.int32)
    actual = new_neighbors[np.lexsort((new_neighbors[:, 1], new_neighbors[:, 0]))]
    np.testing.assert_array_equal(actual, expected)


def test_d_avoid_is_literal_tile_sum():
    import mosaiccuts.orientation as orientation

    image = np.full((20, 20, 3), 127, dtype=np.uint8)
    gradient = np.ones((20, 20), dtype=np.float32)
    costs = orientation.compute_data_costs(
        image,
        gradient,
        tile_size=8,
        orientations=4,
        alignment_weight=-50.0,
        avoidance_weight=20.0,
    )

    # Uniform image gives zero alignment contrast. D_avoid (Eq. 7) is
    # the literal sum over the half-open tile: 20 * pixel count.
    center_costs = costs[10, 10]
    for label, cost in enumerate(center_costs):
        angle = np.pi / 2.0 * label / 4
        py, px = tile_pixels(20, 20, 10, 10, 8, float(angle))
        assert cost == 20.0 * py.size


def test_edge_alignment_score_matches_numba():
    import mosaiccuts.orientation as orientation

    if orientation.njit is None:
        return

    size = 24
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:, size // 2 :, :] = 255
    gradient = np.zeros((size, size), dtype=np.float32)
    labels = np.array([0.0, np.pi / 8.0, np.pi / 4.0, np.pi / 2.0])
    tile_size = 8

    numba_costs = orientation._compute_exact_costs_numba(
        image,
        gradient,
        labels,
        tile_size,
        alignment_weight=1.0,
        avoidance_weight=0.0,
    )

    cx, cy = size // 2, size // 2
    for label_idx, angle in enumerate(labels):
        python_score = orientation.edge_alignment_score(
            image,
            center_x=cx,
            center_y=cy,
            angle=float(angle),
            tile_size=tile_size,
        )
        numba_score = float(numba_costs[cy, cx, label_idx])
        np.testing.assert_allclose(python_score, numba_score, rtol=1e-5)


def test_tile_overlap_table_matches_raster_intersection():
    tile_size = 8
    orientations = 8
    table = get_tile_overlap_table(tile_size, orientations)

    # Verify self-overlap
    for label in range(orientations):
        assert table.overlaps(0, 0, label, label) is True

    # Verify far-away non-overlap
    assert table.overlaps(20, 20, 0, 0) is False

    # Check across various dx, dy, and labels against explicit rasterization
    angles = np.linspace(0.0, np.pi / 2.0, orientations, endpoint=False)
    canvas = 48
    center = 24
    for l1 in (0, 2, 5):
        py1, px1 = tile_pixels(canvas, canvas, center, center, tile_size, float(angles[l1]))
        s1 = set(zip(py1, px1))
        for l2 in (0, 3, 7):
            for dy in range(-10, 11, 2):
                for dx in range(-10, 11, 2):
                    py2, px2 = tile_pixels(
                        canvas, canvas, center + dx, center + dy, tile_size, float(angles[l2])
                    )
                    s2 = set(zip(py2, px2))
                    expected_area = len(s1.intersection(s2))
                    assert table.overlap_area(dx, dy, l1, l2) == expected_area
                    expected = expected_area > 0
                    actual = table.overlaps(dx, dy, l1, l2)
                    assert actual == expected, (
                        f"Mismatch for dx={dx}, dy={dy}, l1={l1}, l2={l2}: "
                        f"table={actual}, expected={expected}"
                    )
                    # Test symmetry
                    assert table.overlaps(-dx, -dy, l2, l1) == actual


def test_visible_area_matches_clipped_raster():
    tile_size = 8
    orientations = 8
    table = get_tile_overlap_table(tile_size, orientations)
    angles = np.linspace(0.0, np.pi / 2.0, orientations, endpoint=False)
    height, width = 13, 17
    ys, xs = np.mgrid[-6:height + 6, -6:width + 6]
    ys, xs = ys.ravel(), xs.ravel()
    for label in (0, 3, 5):
        visible = table.visible_area(xs, ys, label, height, width)
        for x, y, area in zip(xs, ys, visible):
            py, _ = tile_pixels(height, width, x, y, tile_size, angles[label])
            assert area == py.size


def test_eligible_centres_follow_visibility_threshold():
    from mosaiccuts.tiles import eligible_centres

    field = np.zeros((20, 20), dtype=np.int32)
    # Axis-aligned 8x8 tile spans [c - 4, c + 4): at x = 0 half of it is
    # outside, at x = 1 more than half is visible.
    half = eligible_centres(field, 8, 8, 0.5)
    assert half[10, 0] and half[10, 1] and not half[0, 0]
    inside = eligible_centres(field, 8, 8, 1.0)
    assert inside[4, 4] and not inside[3, 4] and inside[16, 16]
    assert not inside[17, 16]
    assert eligible_centres(field, 8, 8, 0.0).all()


def test_grid4_orientation_field_aligns_with_disk_tangent():
    from mosaiccuts.image import unit_gradient
    from mosaiccuts.orientation import build_orientation_field

    size = 64
    center = size // 2
    radius = 20
    yy, xx = np.mgrid[:size, :size]
    dist = np.sqrt((xx - center) ** 2 + (yy - center) ** 2)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[dist <= radius] = 255
    gradient = unit_gradient(image)

    tile_size = 8
    orientations = 32

    field = build_orientation_field(
        image,
        gradient,
        tile_size=tile_size,
        orientations=orientations,
        smoothness_weight=1.5,
        orientation_neighborhood="grid4",
        iterations=5,
    )

    crown_r = radius + tile_size / 2.0
    crown_mask = (dist >= crown_r - 0.75) & (dist <= crown_r + 0.75)
    cy, cx = np.where(crown_mask)

    errors = []
    for y, x in zip(cy, cx):
        theta = np.arctan2(y - center, x - center)
        tangent = (theta + np.pi / 2.0) % (np.pi / 2.0)
        expected = (tangent / (np.pi / 2.0)) * orientations
        actual = field[y, x]
        err = abs(actual - expected)
        err = min(err, orientations - err)
        errors.append(err)

    median_error = float(np.median(errors))
    assert median_error < 2.0, (
        f"Median orientation error {median_error:.2f} >= 2.0 labels"
    )


def test_ring_offsets_lie_within_annulus():
    from mosaiccuts.orientation import get_orientation_ring_offsets

    for tile_size in (4, 8, 12, 16, 30):
        offsets = get_orientation_ring_offsets(tile_size, directions=16)
        assert len(offsets) == len(set(offsets))
        for dy, dx in offsets:
            norm = np.hypot(dy, dx)
            assert tile_size <= norm <= np.sqrt(2.0) * tile_size, (
                f"tile_size={tile_size}, offset={(dy, dx)} with norm {norm} "
                f"outside [{tile_size}, {np.sqrt(2.0) * tile_size}]"
            )


def test_sparse_ring_neighbors_degree_bounded_and_in_bounds():
    from collections import Counter
    from mosaiccuts.orientation import build_orientation_neighbors_sparse

    height, width, tile_size = 32, 32, 8
    neighbors = build_orientation_neighbors_sparse(height, width, tile_size, directions=16)

    assert neighbors.shape[1] == 2
    assert np.all((neighbors[:, 0] >= 0) & (neighbors[:, 0] < height * width))
    assert np.all((neighbors[:, 1] >= 0) & (neighbors[:, 1] < height * width))

    unique_pairs = set(tuple(p) for p in neighbors)
    assert len(unique_pairs) == len(neighbors)

    outgoing_counts = Counter(neighbors[:, 0])
    center_site = (height // 2) * width + (width // 2)
    assert outgoing_counts[center_site] <= 16


def test_ring_orientation_field_aligns_with_disk_tangent():
    from mosaiccuts.image import unit_gradient
    from mosaiccuts.orientation import build_orientation_field

    size = 64
    center = size // 2
    radius = 20
    yy, xx = np.mgrid[:size, :size]
    dist = np.sqrt((xx - center) ** 2 + (yy - center) ** 2)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[dist <= radius] = 255
    gradient = unit_gradient(image)

    tile_size = 8
    orientations = 32

    # "ring" is the scaled neighbourhood calibrated with ws = 1 on the
    # remote side (REVIEWS.md, T11); the default ws = 20 is for "grid4".
    field = build_orientation_field(
        image,
        gradient,
        tile_size=tile_size,
        orientations=orientations,
        smoothness_weight=1.5,
        orientation_neighborhood="ring",
        iterations=5,
    )

    crown_r = radius + tile_size / 2.0
    crown_mask = (dist >= crown_r - 0.75) & (dist <= crown_r + 0.75)
    cy, cx = np.where(crown_mask)

    errors = []
    for y, x in zip(cy, cx):
        theta = np.arctan2(y - center, x - center)
        tangent = (theta + np.pi / 2.0) % (np.pi / 2.0)
        expected = (tangent / (np.pi / 2.0)) * orientations
        actual = field[y, x]
        err = abs(actual - expected)
        err = min(err, orientations - err)
        errors.append(err)

    median_error = float(np.median(errors))
    assert median_error < 2.0, (
        f"Median orientation error {median_error:.2f} >= 2.0 labels"
    )
