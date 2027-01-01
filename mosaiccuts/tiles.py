from dataclasses import dataclass
import functools

import numpy as np
try:
    from numba import njit
except ImportError:
    njit = None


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
    u = dx * cos + dy * sin
    v = dy * cos - dx * sin
    mask = (np.abs(u) <= size / 2.0) & (np.abs(v) <= size / 2.0)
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
        count = 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                dx = x - center_x
                dy = y - center_y
                u = dx * cos + dy * sin
                v = dy * cos - dx * sin
                if abs(u) <= size / 2.0 and abs(v) <= size / 2.0:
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
                if abs(u) <= size / 2.0 and abs(v) <= size / 2.0:
                    ys[index] = y
                    xs[index] = x
                    index += 1
        return ys, xs


class TileOverlapTable:
    """Precomputed lookup table for O(1) tile overlap checking (§6.2.1)."""

    def __init__(self, tile_size: int, orientations: int = 32) -> None:
        self.tile_size = tile_size
        self.orientations = orientations
        self.threshold = np.sqrt(2.0) * tile_size
        self.max_dist = int(np.floor(self.threshold))
        span = 2 * self.max_dist + 1
        self._table = np.full(
            (orientations, orientations, span, span), -1, dtype=np.int8
        )

        pad = tile_size + 2
        canvas = 2 * pad + 1
        center = pad
        angles = np.linspace(0.0, np.pi / 2.0, orientations, endpoint=False)
        self._pixel_offsets = []
        for angle in angles:
            py, px = tile_pixels(
                canvas, canvas, center, center, tile_size, float(angle)
            )
            self._pixel_offsets.append(set(zip(py - center, px - center)))

    def overlaps(self, dx: int, dy: int, label_a: int, label_b: int) -> bool:
        """Return True if tile B at (x+dx, y+dy) overlaps tile A at (x, y)."""
        if abs(dx) > self.max_dist or abs(dy) > self.max_dist:
            return False
        if dx * dx + dy * dy > self.threshold * self.threshold:
            return False

        val = self._table[
            label_a, label_b, dy + self.max_dist, dx + self.max_dist
        ]
        if val != -1:
            return bool(val)

        s1 = self._pixel_offsets[label_a]
        s2 = self._pixel_offsets[label_b]
        is_overlap = any((y + dy, x + dx) in s1 for y, x in s2)

        self._table[
            label_a, label_b, dy + self.max_dist, dx + self.max_dist
        ] = 1 if is_overlap else 0
        self._table[
            label_b, label_a, -dy + self.max_dist, -dx + self.max_dist
        ] = 1 if is_overlap else 0
        return is_overlap

    def overlaps_many(
        self,
        dx: np.ndarray,
        dy: np.ndarray,
        label_a: np.ndarray,
        label_b: np.ndarray,
    ) -> np.ndarray:
        """Vectorised ``overlaps`` for pairs already within ``threshold``.

        Every ``(dx, dy)`` must satisfy ``dx² + dy² <= threshold²``, which
        also bounds ``|dx|`` and ``|dy|`` by ``max_dist``. Entries of the
        table not computed yet are filled with ``overlaps``.
        """
        dx = np.asarray(dx, dtype=np.int64)
        dy = np.asarray(dy, dtype=np.int64)
        label_a = np.asarray(label_a, dtype=np.int64)
        label_b = np.asarray(label_b, dtype=np.int64)
        iy = dy + self.max_dist
        ix = dx + self.max_dist
        values = self._table[label_a, label_b, iy, ix]
        missing = np.flatnonzero(values < 0)
        if missing.size:
            for k in missing:
                self.overlaps(
                    int(dx[k]), int(dy[k]), int(label_a[k]), int(label_b[k])
                )
            values = self._table[label_a, label_b, iy, ix]
        return values == 1


@functools.lru_cache(maxsize=16)
def get_tile_overlap_table(
    tile_size: int, orientations: int = 32
) -> TileOverlapTable:
    """Retrieve or construct a cached TileOverlapTable."""
    return TileOverlapTable(tile_size, orientations)
