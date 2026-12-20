from dataclasses import dataclass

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


def rasterize_square(
    height: int,
    width: int,
    center_x: int,
    center_y: int,
    size: int,
    angle: float,
) -> np.ndarray:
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
    local = (np.abs(u) <= size / 2.0) & (np.abs(v) <= size / 2.0)
    return np.where(local, True, False)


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
