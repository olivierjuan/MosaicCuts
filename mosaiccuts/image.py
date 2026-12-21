from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def load_rgb(source: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(source, np.ndarray):
        image = source
    else:
        image = np.asarray(Image.open(source).convert("RGB"))

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an RGB array")
    if not np.issubdtype(image.dtype, np.floating):
        image = image.astype(np.float32)
    else:
        image = image.astype(np.float32)
        if image.max() <= 1.0:
            image *= 255.0
    return np.clip(image, 0.0, 255.0)


def sobel_magnitude(rgb: np.ndarray) -> np.ndarray:
    gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    return np.hypot(gx, gy).astype(np.float32)


def normalized_gradient(rgb: np.ndarray) -> np.ndarray:
    """Return Sobel magnitude normalized to [0,1] for data costs."""
    normalization = 4.0 * 255.0 * np.sqrt(2.0)
    return np.clip(
        sobel_magnitude(rgb) / normalization,
        0.0,
        1.0,
    ).astype(np.float32)


def unit_gradient(rgb: np.ndarray) -> np.ndarray:
    """Compute the paper's Sobel magnitude for RGB intensities in [0,1]."""
    unit = np.asarray(rgb, dtype=np.float32)
    if unit.max() > 1.0:
        unit = unit / 255.0
    return sobel_magnitude(unit)


def integral_image(values: np.ndarray) -> np.ndarray:
    integral = np.zeros(
        (values.shape[0] + 1, values.shape[1] + 1),
        dtype=np.float64,
    )
    integral[1:, 1:] = np.asarray(values, dtype=np.float64).cumsum(0).cumsum(1)
    return integral


def integral_rgb(image: np.ndarray) -> np.ndarray:
    integral = np.zeros(
        (image.shape[0] + 1, image.shape[1] + 1, 3),
        dtype=np.float64,
    )
    integral[1:, 1:, :] = (
        np.asarray(image, dtype=np.float64).cumsum(0).cumsum(1)
    )
    return integral


def rgb_rect_sum(
    integral: np.ndarray,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
) -> np.ndarray:
    y0 = max(0, y0)
    x0 = max(0, x0)
    y1 = min(integral.shape[0] - 1, y1)
    x1 = min(integral.shape[1] - 1, x1)
    if y1 <= y0 or x1 <= x0:
        return np.zeros(3, dtype=np.float64)
    return (
        integral[y1, x1]
        - integral[y0, x1]
        - integral[y1, x0]
        + integral[y0, x0]
    )


def rect_sum(integral: np.ndarray, y0: int, x0: int, y1: int, x1: int) -> float:
    y0 = max(0, y0)
    x0 = max(0, x0)
    y1 = min(integral.shape[0] - 1, y1)
    x1 = min(integral.shape[1] - 1, x1)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    return float(
        integral[y1, x1]
        - integral[y0, x1]
        - integral[y1, x0]
        + integral[y0, x0]
    )
