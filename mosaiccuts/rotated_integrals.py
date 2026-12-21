from __future__ import annotations

import numpy as np
from scipy import ndimage

from .image import integral_rgb, rgb_rect_sum


class RotatedIntegralTables:
    def __init__(
        self,
        image: np.ndarray,
        orientations: int = 32,
    ) -> None:
        height, width = image.shape[:2]
        self.height = height
        self.width = width
        self.angles = np.linspace(
            0.0,
            np.pi / 2.0,
            orientations,
            endpoint=False,
        )
        self.tables: list[np.ndarray] = []
        for angle in self.angles:
            rotated = np.stack([
                ndimage.rotate(
                    image[..., channel],
                    float(np.degrees(angle)),
                    reshape=False,
                    order=1,
                    mode="constant",
                    cval=0.0,
                )
                for channel in range(3)
            ], axis=-1)
            if rotated.shape[:2] != (height, width):
                rotated = np.asarray(rotated[:height, :width])
            self.tables.append(integral_rgb(rotated))

    def region_contrast(
        self,
        center_x: int,
        center_y: int,
        label: int,
        tile_size: int,
    ) -> float:
        angle = float(self.angles[label])
        cos = float(np.cos(angle))
        sin = float(np.sin(angle))

        half = tile_size / 2.0
        thickness = tile_size / 2.0
        regions = (
            ((0.0, half, -half, half),
             (half, half + thickness, -half, half)),
            ((-half, 0.0, -half, half),
             (-half - thickness, -half, -half, half)),
            ((-half, half, 0.0, half),
             (-half, half, half, half + thickness)),
            ((-half, half, -half, 0.0),
             (-half, half, -half - thickness, -half)),
        )

        rotated_x = int(round(
            self.width / 2.0
            + (center_x - self.width / 2.0) * cos
            - (center_y - self.height / 2.0) * sin
        ))
        rotated_y = int(round(
            self.height / 2.0
            + (center_x - self.width / 2.0) * sin
            + (center_y - self.height / 2.0) * cos
        ))

        maximum = 0.0
        integral = self.tables[label]
        for inner, outer in regions:
            inner_u0, inner_u1, inner_v0, inner_v1 = inner
            outer_u0, outer_u1, outer_v0, outer_v1 = outer
            inner_sum = rgb_rect_sum(
                integral,
                int(round(rotated_y + inner_v0)),
                int(round(rotated_x + inner_u0)),
                int(round(rotated_y + inner_v1)),
                int(round(rotated_x + inner_u1)),
            )
            outer_sum = rgb_rect_sum(
                integral,
                int(round(rotated_y + outer_v0)),
                int(round(rotated_x + outer_u0)),
                int(round(rotated_y + outer_v1)),
                int(round(rotated_x + outer_u1)),
            )
            inner_area = max(
                1.0,
                (inner_u1 - inner_u0) * (inner_v1 - inner_v0),
            )
            outer_area = max(
                1.0,
                (outer_u1 - outer_u0) * (outer_v1 - outer_v0),
            )
            inner_mean = inner_sum / inner_area
            outer_mean = outer_sum / outer_area
            inner_mean = inner_mean / 255.0
            outer_mean = outer_mean / 255.0
            contrast = float(np.linalg.norm(inner_mean - outer_mean))
            maximum = max(maximum, contrast)
        return maximum * (tile_size * tile_size / 2.0)
