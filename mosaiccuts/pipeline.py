from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import colorsys
from PIL import Image
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from .image import load_rgb, unit_gradient
from .layers import generate_mosaic_layers, MosaicLayer
from .orientation import build_orientation_field, compute_data_costs
from .tiles import Tile, tile_pixels
from .stitching import stitch_mosaic_layers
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
    stitching_frames: tuple[np.ndarray, ...] = ()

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

    def save_stitching_gif(
        self,
        path: str | Path,
        duration_ms: int = 100,
    ) -> None:
        if not self.stitching_frames:
            raise ValueError("no stitching frames captured")
        images = [
            Image.fromarray(frame.astype(np.uint8), "RGB")
            for frame in self.stitching_frames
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
        max_iterations: int | None = None,
        grout_colour: tuple[int, int, int] = (40, 40, 40),
        gap_weight: float = 1.0,
        max_layers: int | None = None,
        orientation_neighborhood: Literal["paper", "ring"] = "ring",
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
        self.max_iterations = max_iterations
        self.grout_colour = grout_colour
        self.gap_weight = gap_weight
        self.max_layers = max_layers
        self.orientation_neighborhood = orientation_neighborhood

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
        stitching_frames: list[np.ndarray] = []

        if progress:
            with Progress() as progress_bar:
                task = progress_bar.add_task("Generating mosaic", total=4)
                orientation_task = progress_bar.add_task(
                    "Optimizing orientations",
                    total=max(1, self.iterations * self.orientations),
                    visible=True,
                )
                gradient = unit_gradient(image)
                data_costs = compute_data_costs(
                    image,
                    gradient,
                    self.tile_size,
                    self.orientations,
                    self.alignment_weight,
                    self.avoidance_weight,
                )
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
                    data_costs=data_costs,
                    orientation_neighborhood=self.orientation_neighborhood,
                )
                progress_bar.advance(task)
                mosaic, tiles = self._pack(
                    image,
                    field,
                    data_costs,
                    capture_stitching=capture_expansions,
                    stitching_frames=stitching_frames,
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
            gradient = unit_gradient(image)
            data_costs = compute_data_costs(
                image,
                gradient,
                self.tile_size,
                self.orientations,
                self.alignment_weight,
                self.avoidance_weight,
            )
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
                data_costs=data_costs,
                orientation_neighborhood=self.orientation_neighborhood,
            )
            mosaic, tiles = self._pack(
                image,
                field,
                data_costs,
                capture_stitching=capture_expansions,
                stitching_frames=stitching_frames,
            )

        result = MosaicResult(
            mosaic,
            field,
            tiles,
            tuple(expansion_frames),
            tuple(stitching_frames),
        )
        return result

    def _pack(
        self,
        image: np.ndarray,
        field: np.ndarray,
        data_costs: np.ndarray | None = None,
        capture_stitching: bool = False,
        stitching_frames: list[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, tuple[Tile, ...]]:
        height, width = image.shape[:2]
        if data_costs is None:
            gradient = unit_gradient(image)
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
            max_layers=self.max_layers,
        )

        if not layers:
            grout = np.asarray(self.grout_colour, dtype=np.float32)
            return np.broadcast_to(grout, image.shape).copy(), ()

        rng = np.random.default_rng(self.seed)
        current = layers[int(rng.integers(len(layers)))]
        remaining_layers = list(layers)
        max_iterations = (
            self.max_iterations
            if self.max_iterations is not None
            else 10 * len(layers)
        )

        stitching_attempts = 0
        while stitching_attempts < max_iterations:
            rng.shuffle(remaining_layers)
            improved = False
            current_energy = mosaic_energy(
                current.tiles,
                data_costs,
                self.tile_size,
                self.orientations,
                self.smoothness_weight,
                gap_weight=self.gap_weight,
            )
            for incoming in remaining_layers:
                if stitching_attempts >= max_iterations:
                    break
                candidate = stitch_mosaic_layers(
                    current,
                    incoming,
                    height,
                    width,
                    self.tile_size,
                    self.orientations,
                    data_costs,
                    gap_weight=self.gap_weight,
                    smoothness_weight=self.smoothness_weight,
                )
                stitching_attempts += 1
                candidate_energy = mosaic_energy(
                    candidate.tiles,
                    data_costs,
                    self.tile_size,
                    self.orientations,
                    self.smoothness_weight,
                    gap_weight=self.gap_weight,
                )
                if candidate_energy < current_energy:
                    current = candidate
                    current_energy = candidate_energy
                    improved = True
                    if capture_stitching:
                        frame = np.empty_like(image)
                        frame[:] = np.asarray(
                            self.grout_colour,
                            dtype=np.float32,
                        )
                        occupied_frame = np.zeros(
                            (height, width),
                            dtype=bool,
                        )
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
                            if np.any(occupied_frame[py, px]):
                                continue
                            occupied_frame[py, px] = True
                            pixels = image[py, px]
                            if pixels.size:
                                frame[py, px] = pixels.mean(axis=0)
                        if stitching_frames is not None:
                            stitching_frames.append(
                                np.clip(frame, 0, 255).astype(np.uint8)
                            )
            if not improved:
                break

        output = np.empty_like(image)
        output[:] = np.asarray(self.grout_colour, dtype=np.float32)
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
            if py.size == 0:
                continue

            pixels = image[py, px]
            colour = tuple(float(value) for value in pixels.mean(axis=0))
            output[py, px] = np.asarray(colour)
            selected.append(Tile(
                tile.center_x,
                tile.center_y,
                tile.orientation,
                colour,
            ))

        return output, tuple(selected)
