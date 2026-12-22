from __future__ import annotations

import numpy as np
from scipy import ndimage

from .image import integral_image, integral_rgb, rect_sum, rgb_rect_sum


def _inclusive_range(
    centre: float,
    lo: float,
    hi: float,
    limit: int,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> tuple[int, int]:
    """Pixel indices with ``lo < i - centre`` (or ``<=``) and ``i - centre < hi`` (or ``<=``).

    Returns ``(start, end_exclusive)`` for summed-area-table queries, using
    the fractional rotated centre directly. Rounding it first shifts the
    box by up to half a pixel and degrades SAT means by ~10% on
    localised features (measured on a Gaussian blob).
    """
    if strict_lo:
        start = int(np.floor(centre + lo + 1e-9)) + 1
    else:
        start = int(np.ceil(centre + lo - 1e-9))
    if strict_hi:
        end = int(np.ceil(centre + hi - 1e-9))
    else:
        end = int(np.floor(centre + hi + 1e-9)) + 1
    return int(np.clip(start, 0, limit)), int(np.clip(end, 0, limit))


def _inclusive_ranges(
    centres: np.ndarray,
    lo: float,
    hi: float,
    limit: int,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised :func:`_inclusive_range` over an array of centres."""
    if strict_lo:
        starts = np.floor(centres + lo + 1e-9).astype(np.int64) + 1
    else:
        starts = np.ceil(centres + lo - 1e-9).astype(np.int64)
    if strict_hi:
        ends = np.ceil(centres + hi - 1e-9).astype(np.int64)
    else:
        ends = np.floor(centres + hi + 1e-9).astype(np.int64) + 1
    return np.clip(starts, 0, limit), np.clip(ends, 0, limit)


class RotatedIntegralTables:
    """Summed-Area Tables (SAT) pre-integrated in rotated reference frames."""

    def __init__(
        self,
        image: np.ndarray,
        orientations: int = 32,
    ) -> None:
        height, width = image.shape[:2]
        self.height = height
        self.width = width
        self.orientations = orientations
        self.is_multichannel = image.ndim == 3
        self.angles = np.linspace(
            0.0,
            np.pi / 2.0,
            orientations,
            endpoint=False,
        )
        self.tables: list[np.ndarray] = []
        # Rotated validity masks: 1 where the rotated pixel samples an
        # in-image source, 0 where ndimage.rotate filled with cval=0.
        # Means are renormalised by these counts, matching the
        # brute-force costs, instead of dividing by geometric area.
        self.valid_tables: list[np.ndarray] = []
        mask = np.ones((height, width), dtype=np.float64)
        for angle in self.angles:
            deg = float(np.degrees(angle))
            rotated_mask = ndimage.rotate(
                mask, deg, reshape=False, order=0, mode="constant", cval=0.0
            )
            self.valid_tables.append(integral_image(rotated_mask))
            if self.is_multichannel:
                rotated = np.stack(
                    [
                        ndimage.rotate(
                            image[..., channel].astype(np.float64),
                            deg,
                            reshape=False,
                            # Bilinear: nearest-neighbour rotation
                            # aliases localised features and breaks
                            # SAT means by >10% at small angles.
                            order=1,
                            mode="constant",
                            cval=0.0,
                        )
                        for channel in range(image.shape[2])
                    ],
                    axis=-1,
                )
                if rotated.shape[:2] != (height, width):
                    rotated = np.asarray(rotated[:height, :width])
                self.tables.append(integral_rgb(rotated))
            else:
                rotated = ndimage.rotate(
                    image.astype(np.float64),
                    deg,
                    reshape=False,
                    order=1,
                    mode="constant",
                    cval=0.0,
                )
                if rotated.shape[:2] != (height, width):
                    rotated = np.asarray(rotated[:height, :width])
                self.tables.append(integral_image(rotated))

    def _rotated_center(
        self,
        center_x: int,
        center_y: int,
        label: int,
    ) -> tuple[float, float]:
        angle = float(self.angles[label])
        cos = float(np.cos(angle))
        sin = float(np.sin(angle))
        cx = (self.width - 1) / 2.0
        cy = (self.height - 1) / 2.0
        dx = center_x - cx
        dy = center_y - cy
        rx = cx + dx * cos + dy * sin
        ry = cy - dx * sin + dy * cos
        return rx, ry

    def tile_sum(
        self,
        center_x: int,
        center_y: int,
        label: int,
        tile_size: int,
    ) -> float:
        """Return the sum of values inside tile T(p, phi) using SAT in O(1)."""
        rx, ry = self._rotated_center(center_x, center_y, label)
        half = tile_size / 2.0
        x0, x1 = _inclusive_range(rx, -half, half, self.width, strict_hi=True)
        y0, y1 = _inclusive_range(ry, -half, half, self.height, strict_hi=True)
        return rect_sum(self.tables[label], y0, x0, y1, x1)

    def tile_mean(
        self,
        center_x: int,
        center_y: int,
        label: int,
        tile_size: int,
    ) -> float:
        """Return the mean of values inside tile T(p, phi) using SAT in O(1)."""
        rx, ry = self._rotated_center(center_x, center_y, label)
        half = tile_size / 2.0
        x0, x1 = _inclusive_range(rx, -half, half, self.width, strict_hi=True)
        y0, y1 = _inclusive_range(ry, -half, half, self.height, strict_hi=True)
        count = max(1.0, rect_sum(self.valid_tables[label], y0, x0, y1, x1))
        return rect_sum(self.tables[label], y0, x0, y1, x1) / count

    def region_contrast(
        self,
        center_x: int,
        center_y: int,
        label: int,
        tile_size: int,
    ) -> float:
        """Compute alignment contrast score using SAT in O(1)."""
        if not self.is_multichannel:
            raise ValueError("region_contrast requires a multi-channel image table")

        rx, ry = self._rotated_center(
            center_x, center_y, label
        )
        half = tile_size / 2.0
        thickness = half  # Figure 3: |B_i| = |R_i| = tSize^2/2.
        regions = (
            ((0.0, half, -half, half), (half, half + thickness, -half, half)),
            ((-half, 0.0, -half, half), (-half - thickness, -half, -half, half)),
            ((-half, half, 0.0, half), (-half, half, half, half + thickness)),
            ((-half, half, -half, 0.0), (-half, half, -half - thickness, -half)),
        )

        maximum = 0.0
        integral = self.tables[label]
        # Half-open partition [lo, hi) on every bound: inner and outer
        # share the seam without overlap, as in orientation.py.
        for inner, outer in regions:
            inner_u0, inner_u1, inner_v0, inner_v1 = inner
            outer_u0, outer_u1, outer_v0, outer_v1 = outer
            iy0, iy1 = _inclusive_range(
                ry, inner_v0, inner_v1, self.height, strict_hi=True
            )
            ix0, ix1 = _inclusive_range(
                rx, inner_u0, inner_u1, self.width, strict_hi=True
            )
            oy0, oy1 = _inclusive_range(
                ry, outer_v0, outer_v1, self.height, strict_hi=True
            )
            ox0, ox1 = _inclusive_range(
                rx, outer_u0, outer_u1, self.width, strict_hi=True
            )

            inner_valid = rect_sum(
                self.valid_tables[label], iy0, ix0, iy1, ix1
            )
            outer_valid = rect_sum(
                self.valid_tables[label], oy0, ox0, oy1, ox1
            )
            if inner_valid <= 0.0 or outer_valid <= 0.0:
                continue
            inner_sum = rgb_rect_sum(integral, iy0, ix0, iy1, ix1)
            outer_sum = rgb_rect_sum(integral, oy0, ox0, oy1, ox1)
            inner_mean = (inner_sum / inner_valid) / 255.0
            outer_mean = (outer_sum / outer_valid) / 255.0
            contrast = float(np.linalg.norm(inner_mean - outer_mean))
            maximum = max(maximum, contrast)
        return maximum * (tile_size * tile_size / 2.0)


def compute_data_costs_sat(
    image: np.ndarray,
    gradient: np.ndarray,
    tile_size: int,
    orientations: int = 32,
    alignment_weight: float = -50.0,
    avoidance_weight: float = 20.0,
) -> np.ndarray:
    """Compute the 3D data cost volume using Summed-Area Tables in O(1) per pixel."""
    height, width = image.shape[:2]
    angles = np.linspace(0.0, np.pi / 2.0, orientations, endpoint=False)
    unary = np.empty((height, width, orientations), dtype=np.float32)

    half = tile_size / 2.0
    thickness = half  # Figure 3: |B_i| = |R_i| = tSize^2/2.
    regions = (
        ((0.0, half, -half, half), (half, half + thickness, -half, half)),
        ((-half, 0.0, -half, half), (-half - thickness, -half, -half, half)),
        ((-half, half, 0.0, half), (-half, half, half, half + thickness)),
        ((-half, half, -half, 0.0), (-half, half, -half - thickness, -half)),
    )

    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    xs = np.arange(width, dtype=np.float64)
    ys = np.arange(height, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    dx = grid_x - cx
    dy = grid_y - cy

    for label, angle in enumerate(angles):
        deg = float(np.degrees(angle))
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)

        rot_img = np.stack(
            [
                ndimage.rotate(
                    image[..., c].astype(np.float64),
                    deg,
                    reshape=False,
                    order=1,
                    mode="constant",
                    cval=0.0,
                )
                for c in range(3)
            ],
            axis=-1,
        )
        rot_grad = ndimage.rotate(
            gradient.astype(np.float64),
            deg,
            reshape=False,
            order=1,
            mode="constant",
            cval=0.0,
        )

        sat_img = integral_rgb(rot_img)
        sat_grad = integral_image(rot_grad)
        rot_mask = ndimage.rotate(
            np.ones((height, width), dtype=np.float64),
            deg,
            reshape=False,
            order=0,
            mode="constant",
            cval=0.0,
        )
        sat_valid = integral_image(rot_mask)

        rx = cx + dx * cos_a + dy * sin_a
        ry = cy - dx * sin_a + dy * cos_a

        # Half-open tile [-half, half), matching tile_pixels.
        gx0, gx1 = _inclusive_ranges(rx, -half, half, width, strict_hi=True)
        gy0, gy1 = _inclusive_ranges(ry, -half, half, height, strict_hi=True)

        # Eq. (7) literal sum over the rotated tile box. Out-of-image
        # samples are cval=0 in rot_grad, so they contribute 0.
        avoidance = (
            sat_grad[gy1, gx1]
            - sat_grad[gy0, gx1]
            - sat_grad[gy1, gx0]
            + sat_grad[gy0, gx0]
        )

        max_contrast = np.zeros((height, width), dtype=np.float64)
        for inner, outer in regions:
            iu0, iu1, iv0, iv1 = inner
            ou0, ou1, ov0, ov1 = outer

            ix0, ix1 = _inclusive_ranges(rx, iu0, iu1, width, strict_hi=True)
            iy0, iy1 = _inclusive_ranges(ry, iv0, iv1, height, strict_hi=True)

            ox0, ox1 = _inclusive_ranges(
                rx, ou0, ou1, width, strict_hi=True
            )
            oy0, oy1 = _inclusive_ranges(
                ry, ov0, ov1, height, strict_hi=True
            )

            isum = (
                sat_img[iy1, ix1]
                - sat_img[iy0, ix1]
                - sat_img[iy1, ix0]
                + sat_img[iy0, ix0]
            )
            osum = (
                sat_img[oy1, ox1]
                - sat_img[oy0, ox1]
                - sat_img[oy1, ox0]
                + sat_img[oy0, ox0]
            )
            icount = (
                sat_valid[iy1, ix1]
                - sat_valid[iy0, ix1]
                - sat_valid[iy1, ix0]
                + sat_valid[iy0, ix0]
            )
            ocount = (
                sat_valid[oy1, ox1]
                - sat_valid[oy0, ox1]
                - sat_valid[oy1, ox0]
                + sat_valid[oy0, ox0]
            )

            # Side with no valid (in-image) samples in either region:
            # no evidence, skip instead of contrasting against black
            # zero-fill, as in the Numba and fallback paths.
            valid_side = (icount > 0.0) & (ocount > 0.0)
            imean = isum / np.maximum(icount, 1.0)[..., None] / 255.0
            omean = osum / np.maximum(ocount, 1.0)[..., None] / 255.0

            contrast = np.sqrt(np.sum((imean - omean) ** 2, axis=-1))
            max_contrast = np.maximum(
                max_contrast, np.where(valid_side, contrast, 0.0)
            )

        alignment = max_contrast * (tile_size * tile_size / 2.0)
        unary[:, :, label] = (
            alignment_weight * alignment + avoidance_weight * avoidance
        ).astype(np.float32)

    return unary
