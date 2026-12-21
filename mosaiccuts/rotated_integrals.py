from __future__ import annotations

import numpy as np
from scipy import ndimage

from .image import integral_image, integral_rgb, rect_sum, rgb_rect_sum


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
        for angle in self.angles:
            deg = float(np.degrees(angle))
            if self.is_multichannel:
                rotated = np.stack(
                    [
                        ndimage.rotate(
                            image[..., channel].astype(np.float64),
                            deg,
                            reshape=False,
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
        x0 = int(np.clip(round(rx - half), 0, self.width))
        x1 = int(np.clip(round(rx + half), 0, self.width))
        y0 = int(np.clip(round(ry - half), 0, self.height))
        y1 = int(np.clip(round(ry + half), 0, self.height))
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
        x0 = int(np.clip(round(rx - half), 0, self.width))
        x1 = int(np.clip(round(rx + half), 0, self.width))
        y0 = int(np.clip(round(ry - half), 0, self.height))
        y1 = int(np.clip(round(ry + half), 0, self.height))
        area = max(1, (x1 - x0) * (y1 - y0))
        return rect_sum(self.tables[label], y0, x0, y1, x1) / area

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

        rx, ry = self._rotated_center(center_x, center_y, label)
        half = tile_size / 2.0
        thickness = tile_size / 2.0
        regions = (
            ((0.0, half, -half, half), (half, half + thickness, -half, half)),
            ((-half, 0.0, -half, half), (-half - thickness, -half, -half, half)),
            ((-half, half, 0.0, half), (-half, half, half, half + thickness)),
            ((-half, half, -half, 0.0), (-half, half, -half - thickness, -half)),
        )

        maximum = 0.0
        integral = self.tables[label]
        for inner, outer in regions:
            inner_u0, inner_u1, inner_v0, inner_v1 = inner
            outer_u0, outer_u1, outer_v0, outer_v1 = outer
            iy0 = int(np.clip(round(ry + inner_v0), 0, self.height))
            iy1 = int(np.clip(round(ry + inner_v1), 0, self.height))
            ix0 = int(np.clip(round(rx + inner_u0), 0, self.width))
            ix1 = int(np.clip(round(rx + inner_u1), 0, self.width))
            oy0 = int(np.clip(round(ry + outer_v0), 0, self.height))
            oy1 = int(np.clip(round(ry + outer_v1), 0, self.height))
            ox0 = int(np.clip(round(rx + outer_u0), 0, self.width))
            ox1 = int(np.clip(round(rx + outer_u1), 0, self.width))

            inner_sum = rgb_rect_sum(integral, iy0, ix0, iy1, ix1)
            outer_sum = rgb_rect_sum(integral, oy0, ox0, oy1, ox1)
            inner_area = max(1.0, float((iy1 - iy0) * (ix1 - ix0)))
            outer_area = max(1.0, float((oy1 - oy0) * (ox1 - ox0)))
            inner_mean = (inner_sum / inner_area) / 255.0
            outer_mean = (outer_sum / outer_area) / 255.0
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
    thickness = tile_size / 2.0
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

        rx = np.round(cx + dx * cos_a + dy * sin_a).astype(np.int64)
        ry = np.round(cy - dx * sin_a + dy * cos_a).astype(np.int64)

        gx0 = np.clip(rx - int(round(half)), 0, width)
        gx1 = np.clip(rx + int(round(half)), 0, width)
        gy0 = np.clip(ry - int(round(half)), 0, height)
        gy1 = np.clip(ry + int(round(half)), 0, height)

        g_sum = (
            sat_grad[gy1, gx1]
            - sat_grad[gy0, gx1]
            - sat_grad[gy1, gx0]
            + sat_grad[gy0, gx0]
        )
        g_area = np.maximum(1, (gx1 - gx0) * (gy1 - gy0))
        avoidance = (g_sum / g_area) * (tile_size * tile_size)

        max_contrast = np.zeros((height, width), dtype=np.float64)
        for inner, outer in regions:
            iu0, iu1, iv0, iv1 = inner
            ou0, ou1, ov0, ov1 = outer

            ix0 = np.clip(rx + int(round(iu0)), 0, width)
            ix1 = np.clip(rx + int(round(iu1)), 0, width)
            iy0 = np.clip(ry + int(round(iv0)), 0, height)
            iy1 = np.clip(ry + int(round(iv1)), 0, height)

            ox0 = np.clip(rx + int(round(ou0)), 0, width)
            ox1 = np.clip(rx + int(round(ou1)), 0, width)
            oy0 = np.clip(ry + int(round(ov0)), 0, height)
            oy1 = np.clip(ry + int(round(ov1)), 0, height)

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

            iarea = np.maximum(1, (ix1 - ix0) * (iy1 - iy0))[..., None]
            oarea = np.maximum(1, (ox1 - ox0) * (oy1 - oy0))[..., None]

            imean = isum / iarea / 255.0
            omean = osum / oarea / 255.0

            contrast = np.sqrt(np.sum((imean - omean) ** 2, axis=-1))
            max_contrast = np.maximum(max_contrast, contrast)

        alignment = max_contrast * (tile_size * tile_size / 2.0)
        unary[:, :, label] = (
            alignment_weight * alignment + avoidance_weight * avoidance
        ).astype(np.float32)

    return unary
