from dataclasses import dataclass
import functools

import numpy as np
from scipy.spatial import cKDTree

from ._jit import jit, njit, prange


@dataclass(frozen=True)
class Tile:
    center_x: int
    center_y: int
    orientation: int
    average_colour: tuple[float, float, float]


def tile_pixels(
    height: int,
    width: int,
    center_x: int,
    center_y: int,
    size: int,
    angle: float,
) -> tuple[np.ndarray, np.ndarray]:
    if njit is not None:
        return _tile_pixels_numba(
            height,
            width,
            center_x,
            center_y,
            size,
            angle,
        )

    radius = int(np.ceil(np.sqrt(2.0) * size / 2.0)) + 1
    y0 = max(0, center_y - radius)
    y1 = min(height, center_y + radius + 1)
    x0 = max(0, center_x - radius)
    x1 = min(width, center_x + radius + 1)

    ys = np.arange(y0, y1)
    xs = np.arange(x0, x1)
    dy = ys[:, None] - center_y
    dx = xs[None, :] - center_x
    cos = float(np.cos(angle))
    sin = float(np.sin(angle))
    # Snap cardinal angles: cos(pi/2) = 6e-17, not 0, would flip
    # half-open boundary pixels and break 90-degree symmetry.
    if abs(cos) < 1e-12:
        cos = 0.0
    elif abs(abs(cos) - 1.0) < 1e-12:
        cos = float(np.sign(cos))
    if abs(sin) < 1e-12:
        sin = 0.0
    elif abs(abs(sin) - 1.0) < 1e-12:
        sin = float(np.sign(sin))
    u = dx * cos + dy * sin
    v = dy * cos - dx * sin
    # Half-open tile: -half <= u, v < half. Gives exactly size^2 pixels
    # for axis-aligned tiles and no shared boundary pixel between tiles
    # centred size apart (the paper defines T(p, phi) geometrically).
    mask = (u >= -size / 2.0) & (u < size / 2.0) & (v >= -size / 2.0) & (v < size / 2.0)
    local_y, local_x = np.nonzero(mask)
    return ys[local_y], xs[local_x]


if njit is not None:
    @njit(cache=True)
    def _tile_pixels_numba(
        height: int,
        width: int,
        center_x: int,
        center_y: int,
        size: int,
        angle: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        radius = int(np.ceil(np.sqrt(2.0) * size / 2.0)) + 1
        y0 = max(0, center_y - radius)
        y1 = min(height, center_y + radius + 1)
        x0 = max(0, center_x - radius)
        x1 = min(width, center_x + radius + 1)
        cos = float(np.cos(angle))
        sin = float(np.sin(angle))
        if abs(cos) < 1e-12:
            cos = 0.0
        elif abs(abs(cos) - 1.0) < 1e-12:
            cos = float(np.sign(cos))
        if abs(sin) < 1e-12:
            sin = 0.0
        elif abs(abs(sin) - 1.0) < 1e-12:
            sin = float(np.sign(sin))
        count = 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                dx = x - center_x
                dy = y - center_y
                u = dx * cos + dy * sin
                v = dy * cos - dx * sin
                if -size / 2.0 <= u < size / 2.0 and -size / 2.0 <= v < size / 2.0:
                    count += 1
        ys = np.empty(count, dtype=np.int64)
        xs = np.empty(count, dtype=np.int64)
        index = 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                dx = x - center_x
                dy = y - center_y
                u = dx * cos + dy * sin
                v = dy * cos - dx * sin
                if -size / 2.0 <= u < size / 2.0 and -size / 2.0 <= v < size / 2.0:
                    ys[index] = y
                    xs[index] = x
                    index += 1
        return ys, xs


@jit(parallel=True)
def _overlap_areas(offsets_y, offsets_x, counts, max_dist, table):
    # Tile B centred at d from tile A shares the pixel oa = d + ob, so
    # every pixel pair (oa, ob) adds one to the area at d = oa - ob.
    for label_a in prange(counts.shape[0]):
        for label_b in range(counts.shape[0]):
            for i in range(counts[label_a]):
                ay = offsets_y[label_a, i]
                ax = offsets_x[label_a, i]
                for j in range(counts[label_b]):
                    dy = ay - offsets_y[label_b, j]
                    dx = ax - offsets_x[label_b, j]
                    if abs(dy) <= max_dist and abs(dx) <= max_dist:
                        table[label_a, label_b, dy + max_dist, dx + max_dist] += 1


@jit()
def _index_map(xs, ys, labels, offsets_y, offsets_x, counts, out):
    height, width = out.shape
    overlap = False
    for tile in range(xs.shape[0]):
        label = labels[tile]
        for k in range(counts[label]):
            y = ys[tile] + offsets_y[label, k]
            x = xs[tile] + offsets_x[label, k]
            if 0 <= y < height and 0 <= x < width:
                if out[y, x] >= 0:
                    overlap = True
                out[y, x] = tile
    return overlap


class TileOverlapTable:
    """Table of tile overlap areas (§6.2.1 and 2010 §7).

    The overlap of two rasterized tiles depends only on their labels and
    relative offset, so all areas are computed once and then read in
    O(1), singly (``overlap_area``) or as an array (``table``, indexed
    ``[label_a, label_b, dy + max_dist, dx + max_dist]``). Areas are those
    of the unclipped tiles (the image border is ignored);
    ``visible_area`` gives the part of a tile inside the image.
    ``offsets_y``/``offsets_x`` hold, per label, the ``areas[label]``
    pixel offsets of the tile from its centre.
    """

    def __init__(self, tile_size: int, orientations: int = 32) -> None:
        self.tile_size = tile_size
        self.orientations = orientations
        self.threshold = np.sqrt(2.0) * tile_size
        self.max_dist = int(np.floor(self.threshold))

        pad = tile_size + 2
        canvas = 2 * pad + 1
        center = pad
        angles = np.linspace(0.0, np.pi / 2.0, orientations, endpoint=False)
        per_label: list[tuple[np.ndarray, np.ndarray]] = []
        self.areas = np.empty(orientations, dtype=np.int64)
        # Per label: offset bounding box (y0, x0) and the prefix sums of
        # its indicator grid, for O(1) visible-area queries.
        self._origins: list[tuple[int, int]] = []
        self._prefix: list[np.ndarray] = []
        for label, angle in enumerate(angles):
            py, px = tile_pixels(
                canvas, canvas, center, center, tile_size, float(angle)
            )
            oy = py - center
            ox = px - center
            per_label.append((oy, ox))
            self.areas[label] = oy.size
            y0, x0 = int(oy.min()), int(ox.min())
            grid = np.zeros(
                (int(oy.max()) - y0 + 1, int(ox.max()) - x0 + 1),
                dtype=np.int64,
            )
            grid[oy - y0, ox - x0] = 1
            prefix = np.zeros(
                (grid.shape[0] + 1, grid.shape[1] + 1), dtype=np.int64
            )
            prefix[1:, 1:] = grid.cumsum(axis=0).cumsum(axis=1)
            self._origins.append((y0, x0))
            self._prefix.append(prefix)

        self.offsets_y = np.zeros(
            (orientations, int(self.areas.max())), dtype=np.int64
        )
        self.offsets_x = np.zeros_like(self.offsets_y)
        for label, (oy, ox) in enumerate(per_label):
            self.offsets_y[label, : oy.size] = oy
            self.offsets_x[label, : ox.size] = ox
        # Largest |offset| of any tile pixel from its centre.
        self.reach = int(
            max(np.abs(self.offsets_y).max(), np.abs(self.offsets_x).max())
        )

        span = 2 * self.max_dist + 1
        area_dtype = (
            np.int16
            if tile_size * tile_size <= np.iinfo(np.int16).max
            else np.int32
        )
        self.table = np.zeros(
            (orientations, orientations, span, span), dtype=area_dtype
        )
        _overlap_areas(
            self.offsets_y, self.offsets_x, self.areas, self.max_dist,
            self.table,
        )
        # Rasterized tiles never overlap beyond the disk; zeroing it
        # keeps the table consistent with ``close_pairs``.
        offsets = np.arange(-self.max_dist, self.max_dist + 1)
        outside = (
            offsets[:, None] ** 2 + offsets[None, :] ** 2
            > self.threshold * self.threshold
        )
        self.table[:, :, outside] = 0

    def overlap_area(
        self, dx: int, dy: int, label_a: int, label_b: int
    ) -> int:
        """Pixels shared by tile A at (x, y) and tile B at (x+dx, y+dy)."""
        if abs(dx) > self.max_dist or abs(dy) > self.max_dist:
            return 0
        return int(
            self.table[
                label_a, label_b, dy + self.max_dist, dx + self.max_dist
            ]
        )

    def overlap_areas(
        self,
        dx: np.ndarray,
        dy: np.ndarray,
        label_a: np.ndarray,
        label_b: np.ndarray,
    ) -> np.ndarray:
        """Vectorised ``overlap_area`` for offsets within ``max_dist``."""
        return self.table[
            label_a, label_b, dy + self.max_dist, dx + self.max_dist
        ]

    def overlaps(self, dx: int, dy: int, label_a: int, label_b: int) -> bool:
        """Return True if tile B at (x+dx, y+dy) overlaps tile A at (x, y)."""
        return self.overlap_area(dx, dy, label_a, label_b) > 0

    def visible_area(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        label: int,
        height: int,
        width: int,
    ) -> np.ndarray:
        """Pixels of each tile centred at (xs, ys) that lie in the image."""
        y0, x0 = self._origins[label]
        prefix = self._prefix[label]
        rows, cols = prefix.shape[0] - 1, prefix.shape[1] - 1
        # Offset oy is visible iff 0 <= y + oy < height.
        r0 = np.clip(-ys - y0, 0, rows)
        r1 = np.clip(height - ys - y0, r0, rows)
        c0 = np.clip(-xs - x0, 0, cols)
        c1 = np.clip(width - xs - x0, c0, cols)
        return (
            prefix[r1, c1] - prefix[r0, c1] - prefix[r1, c0] + prefix[r0, c0]
        )

    def overlaps_many(
        self,
        dx: np.ndarray,
        dy: np.ndarray,
        label_a: np.ndarray,
        label_b: np.ndarray,
    ) -> np.ndarray:
        """Vectorised ``overlaps`` for pairs already within ``threshold``.

        Every ``(dx, dy)`` must satisfy ``|dx|``, ``|dy|`` <= ``max_dist``.
        """
        return self.overlap_areas(
            np.asarray(dx, dtype=np.int64),
            np.asarray(dy, dtype=np.int64),
            np.asarray(label_a, dtype=np.int64),
            np.asarray(label_b, dtype=np.int64),
        ) > 0


@functools.lru_cache(maxsize=16)
def get_tile_overlap_table(
    tile_size: int, orientations: int = 32
) -> TileOverlapTable:
    """Retrieve or construct a cached TileOverlapTable."""
    return TileOverlapTable(tile_size, orientations)


def tile_arrays(tiles) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre x, centre y and label of each tile, as int64 arrays."""
    values = np.array(
        [(tile.center_x, tile.center_y, tile.orientation) for tile in tiles],
        dtype=np.int64,
    ).reshape(-1, 3)
    return values[:, 0].copy(), values[:, 1].copy(), values[:, 2].copy()


def tile_index_map(
    height: int,
    width: int,
    xs: np.ndarray,
    ys: np.ndarray,
    labels: np.ndarray,
    tile_size: int,
    orientations: int,
) -> tuple[np.ndarray, bool]:
    """Per pixel, the index of the tile covering it (-1 if none).

    Tiles are rasterized as by ``tile_pixels`` and clipped to the image.
    The flag is True if two tiles share an image pixel; the later tile
    then wins the pixel.
    """
    table = get_tile_overlap_table(tile_size, orientations)
    out = np.full((height, width), -1, dtype=np.int64)
    overlap = _index_map(
        np.asarray(xs, dtype=np.int64),
        np.asarray(ys, dtype=np.int64),
        np.asarray(labels, dtype=np.int64),
        table.offsets_y,
        table.offsets_x,
        table.areas,
        out,
    )
    return out, bool(overlap)


def close_pairs(
    xs_a: np.ndarray,
    ys_a: np.ndarray,
    xs_b: np.ndarray | None,
    ys_b: np.ndarray | None,
    tile_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (i, j) of centres at distance <= sqrt(2) * tile_size.

    Pairs A[i], B[j] between two sets, or i < j within A when B is None.
    Beyond this distance two tiles can neither overlap nor be neighbours
    (2010 §5.2 and §6.2.2).
    """
    threshold = np.sqrt(2.0) * tile_size
    empty = np.empty(0, dtype=np.int64)
    if len(xs_a) == 0 or (xs_b is not None and len(xs_b) == 0):
        return empty, empty
    tree_a = cKDTree(np.stack([xs_a, ys_a], axis=1))
    # The tree is queried slightly wider and the exact integer test
    # below decides, so float rounding cannot drop a boundary pair.
    radius = threshold + 1e-6
    if xs_b is None:
        pairs = tree_a.query_pairs(radius, output_type="ndarray")
        i, j = pairs[:, 0], pairs[:, 1]
        xs_b, ys_b = xs_a, ys_a
    else:
        tree_b = cKDTree(np.stack([xs_b, ys_b], axis=1))
        # The ndarray output keeps zero-distance pairs.
        pairs = tree_a.sparse_distance_matrix(
            tree_b, radius, output_type="ndarray"
        )
        i, j = pairs["i"], pairs["j"]
    dx = xs_b[j] - xs_a[i]
    dy = ys_b[j] - ys_a[i]
    keep = dx * dx + dy * dy <= threshold * threshold
    return i[keep].astype(np.int64), j[keep].astype(np.int64)


def eligible_centres(
    orientation_field: np.ndarray,
    tile_size: int,
    orientations: int,
    min_visibility: float,
) -> np.ndarray:
    """Centres whose tile keeps at least ``min_visibility`` of its area.

    The papers do not say how tiles crossing the image border are
    handled. A tile centred at p with label phi*_p is a candidate only
    if ``visible_area >= min_visibility * area``: 0 accepts any clipped
    tile, 1 only tiles entirely inside the image.
    """
    height, width = orientation_field.shape
    if min_visibility <= 0.0:
        return np.ones((height, width), dtype=bool)
    table = get_tile_overlap_table(tile_size, orientations)
    eligible = np.empty((height, width), dtype=bool)
    ys, xs = np.mgrid[:height, :width]
    for label in np.unique(orientation_field):
        mask = orientation_field == label
        visible = table.visible_area(
            xs[mask], ys[mask], int(label), height, width
        )
        eligible[mask] = visible >= min_visibility * table.areas[label]
    return eligible
