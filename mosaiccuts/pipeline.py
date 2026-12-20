from dataclasses import dataclass
from pathlib import Path

import numpy as np
from typing import Literal
from PIL import Image
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from .image import load_rgb, sobel_magnitude
from .layers import generate_mosaic_layers, MosaicLayer
from .orientation import build_orientation_field
from .tiles import Tile, tile_pixels
from .stitching import stitch_mosaic_layers
from .visibility import optimize_visibility


@dataclass(frozen=True)
class MosaicResult:
    image: np.ndarray
    orientation_field: np.ndarray
    tiles: tuple[Tile, ...]

    def save(self, path: str | Path) -> None:
        Image.fromarray(np.clip(self.image, 0, 255).astype(np.uint8), "RGB").save(path)


class MosaicCuts:
    def __init__(
        self,
        tile_size: int = 30,
        orientations: int = 32,
        alignment_weight: float = -50.0,
        avoidance_weight: float = 20.0,
        smoothness_weight: float = 20.0,
        iterations: int = 5,
        seed: int | None = None,
        packing_method: Literal["layers", "direct"] = "layers",
    ) -> None:
        if tile_size < 2:
            raise ValueError("tile_size must be at least 2")
        if orientations < 2:
            raise ValueError("orientations must be at least 2")
        self.tile_size = tile_size
        self.orientations = orientations
        self.alignment_weight = alignment_weight
        self.avoidance_weight = avoidance_weight
        self.smoothness_weight = smoothness_weight
        self.iterations = iterations
        self.seed = seed
        self.packing_method = packing_method

    def render(
        self,
        source: str | Path | np.ndarray,
        progress: bool = False,
    ) -> MosaicResult:
        image = load_rgb(source)
        height, width = image.shape[:2]

        if progress:
            with Progress() as progress_bar:
                task = progress_bar.add_task("Generating mosaic", total=4)
                orientation_task = progress_bar.add_task(
                    "Optimizing orientations",
                    total=max(1, self.iterations * self.orientations),
                    visible=True,
                )
                gradient = sobel_magnitude(image)
                progress_bar.advance(task)
                def orientation_callback(
                    pass_index: int,
                    alpha: int,
                    energy: int,
                    changed: bool,
                ) -> None:
                    status = "changed" if changed else "unchanged"
                    progress_bar.update(
                        orientation_task,
                        advance=1,
                        description=(
                            f"Orientations pass {pass_index + 1}, "
                            f"alpha {alpha}: energy {energy} ({status})"
                        ),
                    )

                field = build_orientation_field(
                    image,
                    gradient,
                    self.tile_size,
                    self.orientations,
                    self.alignment_weight,
                    self.avoidance_weight,
                    self.smoothness_weight,
                    self.iterations,
                    callback=orientation_callback,
                )
                progress_bar.advance(task)
                mosaic, tiles = (
                    self._pack_direct(image, field, gradient)
                    if self.packing_method == "direct"
                    else self._pack(image, field)
                )
                progress_bar.advance(task)
                coverage = sum(
                    len(tile_pixels(
                        height,
                        width,
                        tile.center_x,
                        tile.center_y,
                        self.tile_size,
                        np.pi / 2.0 * tile.orientation / self.orientations,
                    )[0])
                    for tile in tiles
                )
                progress_bar.advance(task)
        else:
            gradient = sobel_magnitude(image)
            field = build_orientation_field(
                image,
                gradient,
                self.tile_size,
                self.orientations,
                self.alignment_weight,
                self.avoidance_weight,
                self.smoothness_weight,
                self.iterations,
            )
            mosaic, tiles = (
                self._pack_direct(image, field, gradient)
                if self.packing_method == "direct"
                else self._pack(image, field)
            )

        return MosaicResult(mosaic, field, tiles)

    def _pack_direct(
        self,
        image: np.ndarray,
        field: np.ndarray,
        gradient: np.ndarray,
    ) -> tuple[np.ndarray, tuple[Tile, ...]]:
        height, width = image.shape[:2]
        selected = optimize_visibility(
            image,
            field,
            gradient,
            self.tile_size,
            self.orientations,
            seed=self.seed,
            alignment_weight=self.alignment_weight,
            avoidance_weight=self.avoidance_weight,
        )

        output = image.copy()
        occupied = np.zeros((height, width), dtype=bool)
        final_tiles: list[Tile] = []
        for tile in selected:
            angle = np.pi / 2.0 * tile.orientation / self.orientations
            py, px = tile_pixels(
                height,
                width,
                tile.center_x,
                tile.center_y,
                self.tile_size,
                angle,
            )
            if py.size == 0 or np.any(occupied[py, px]):
                continue
            pixels = image[py, px]
            colour = tuple(float(value) for value in pixels.mean(axis=0))
            output[py, px] = np.asarray(colour)
            occupied[py, px] = True
            final_tiles.append(Tile(
                center_x=tile.center_x,
                center_y=tile.center_y,
                orientation=tile.orientation,
                average_colour=colour,
            ))
        return output, tuple(final_tiles)

    def _pack(
        self,
        image: np.ndarray,
        field: np.ndarray,
    ) -> tuple[np.ndarray, tuple[Tile, ...]]:
        height, width = image.shape[:2]
        gradient = sobel_magnitude(image)
        layers = generate_mosaic_layers(
            height,
            width,
            field,
            self.tile_size,
            self.orientations,
            seed=self.seed,
            max_layers=32,
        )

        if not layers:
            return image.copy(), ()

        current = layers[0]
        rng = np.random.default_rng(self.seed)
        incoming_layers = list(layers[1:])
        rng.shuffle(incoming_layers)
        for incoming in incoming_layers:
            current = stitch_mosaic_layers(
                current,
                incoming,
                height,
                width,
                self.tile_size,
                self.orientations,
                gradient,
            )

        output = image.copy()
        occupied = np.zeros((height, width), dtype=bool)
        selected: list[Tile] = []
        for tile in current.tiles:
            angle = np.pi / 2.0 * tile.orientation / self.orientations
            py, px = tile_pixels(
                height,
                width,
                tile.center_x,
                tile.center_y,
                self.tile_size,
                angle,
            )
            if py.size == 0 or np.any(occupied[py, px]):
                continue

            pixels = image[py, px]
            colour = tuple(float(value) for value in pixels.mean(axis=0))
            output[py, px] = np.asarray(colour)
            occupied[py, px] = True
            label = int(round(angle * self.orientations / (np.pi / 2.0))) % self.orientations
            selected.append(Tile(
                tile.center_x,
                tile.center_y,
                label,
                colour,
            ))

        return output, tuple(selected)
