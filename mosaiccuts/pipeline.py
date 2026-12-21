from dataclasses import dataclass
from pathlib import Path

import numpy as np
import colorsys
from typing import Literal
from PIL import Image
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from .image import load_rgb, normalized_gradient
from .layers import generate_mosaic_layers, MosaicLayer
from .orientation import build_orientation_field, compute_data_costs
from .tiles import Tile, tile_pixels
from .stitching import stitch_mosaic_layers
from .visibility import optimize_visibility
from .energy import mosaic_energy


def field_to_rgb(field: np.ndarray, orientations: int) -> np.ndarray:
    height, width = field.shape
    frame = np.empty((height, width, 3), dtype=np.uint8)
    palette = []
    for label in range(orientations):
        hue = (label / orientations) % 1.0
        rgb = colorsys.hsv_to_rgb(hue, 0.75, 0.95)
        palette.append(tuple(int(channel * 255) for channel in rgb))
    palette_array = np.asarray(palette, dtype=np.uint8)
    labels = np.clip(field, 0, orientations - 1)
    frame = palette_array[labels]
    return frame


@dataclass(frozen=True)
class MosaicResult:
    image: np.ndarray
    orientation_field: np.ndarray
    tiles: tuple[Tile, ...]
    expansion_frames: tuple[np.ndarray, ...] = ()

    def save(self, path: str | Path) -> None:
        Image.fromarray(np.clip(self.image, 0, 255).astype(np.uint8), "RGB").save(path)

    def save_expansion_gif(
        self,
        path: str | Path,
        duration_ms: int = 100,
    ) -> None:
        if not self.expansion_frames:
            raise ValueError("no expansion frames captured")
        images = [
            Image.fromarray(frame.astype(np.uint8), "RGB")
            for frame in self.expansion_frames
        ]
        images[0].save(
            path,
            save_all=True,
            append_images=images[1:],
            duration=duration_ms,
            loop=0,
        )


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
        max_iterations: int | None = None,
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
        self.max_iterations = max_iterations

    def render(
        self,
        source: str | Path | np.ndarray,
        progress: bool = False,
        capture_expansions: bool = False,
        gif_path: str | Path | None = None,
        gif_duration_ms: int = 100,
    ) -> MosaicResult:
        image = load_rgb(source)
        height, width = image.shape[:2]
        expansion_frames: list[np.ndarray] = []

        if progress:
            with Progress() as progress_bar:
                task = progress_bar.add_task("Generating mosaic", total=4)
                orientation_task = progress_bar.add_task(
                    "Optimizing orientations",
                    total=max(1, self.iterations * self.orientations),
                    visible=True,
                )
                gradient = normalized_gradient(image)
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

                def capture_callback(
                    pass_index: int,
                    alpha: int,
                    energy: int,
                    changed: bool,
                    labels: np.ndarray,
                ) -> None:
                    orientation_callback(
                        pass_index,
                        alpha,
                        energy,
                        changed,
                    )
                    if capture_expansions:
                        field_frame = labels.reshape(height, width)
                        expansion_frames.append(
                            field_to_rgb(field_frame, self.orientations)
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
                    capture_callback=(
                        capture_callback
                        if capture_expansions
                        else None
                    ),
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
            gradient = normalized_gradient(image)
            def capture_callback(
                pass_index: int,
                alpha: int,
                energy: int,
                changed: bool,
                labels: np.ndarray,
            ) -> None:
                if capture_expansions:
                    field_frame = labels.reshape(height, width)
                    expansion_frames.append(
                        field_to_rgb(field_frame, self.orientations)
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
                capture_callback=(
                    capture_callback
                    if capture_expansions
                    else None
                ),
            )
            mosaic, tiles = (
                self._pack_direct(image, field, gradient)
                if self.packing_method == "direct"
                else self._pack(image, field)
            )

        result = MosaicResult(
            mosaic,
            field,
            tiles,
            tuple(expansion_frames),
        )
        if gif_path is not None:
            if not expansion_frames:
                raise ValueError(
                    "capture_expansions must be enabled when gif_path is provided"
                )
            result.save_expansion_gif(gif_path, gif_duration_ms)
        return result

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
        gradient = normalized_gradient(image)
        data_costs = compute_data_costs(
            image,
            gradient,
            self.tile_size,
            self.orientations,
            self.alignment_weight,
            self.avoidance_weight,
        )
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

        rng = np.random.default_rng(self.seed)
        current = layers[int(rng.integers(len(layers)))]
        remaining_layers = list(layers)
        max_iterations = (
            self.max_iterations
            if self.max_iterations is not None
            else 10 * len(layers)
        )

        iterations = 0
        while iterations < max_iterations:
            rng.shuffle(remaining_layers)
            improved = False
            for incoming in remaining_layers:
                candidate = stitch_mosaic_layers(
                    current,
                    incoming,
                    height,
                    width,
                    self.tile_size,
                    self.orientations,
                    data_costs,
                    gap_weight=1.0,
                    smoothness_weight=self.smoothness_weight,
                )
                candidate_energy = mosaic_energy(
                    candidate.tiles,
                    data_costs,
                    self.tile_size,
                    self.orientations,
                    self.smoothness_weight,
                    gap_weight=1.0,
                )
                current_energy = mosaic_energy(
                    current.tiles,
                    data_costs,
                    self.tile_size,
                    self.orientations,
                    self.smoothness_weight,
                    gap_weight=1.0,
                )
                if candidate_energy < current_energy:
                    current = candidate
                    improved = True
            iterations += 1
            if not improved:
                break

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
