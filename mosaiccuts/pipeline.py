from collections.abc import Callable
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
from .colgen import ColgenCallback, place_tiles_colgen
from .placement import PlacementCallback, min_window, place_tiles
from .tiles import Tile, tile_index_map
from .stitching import stitch_mosaic_layers, stitch_mosaic_layers_2007
from .energy import gap_energy, mosaic_energy

# (pass_index, attempt in pass, layers in pass, current energy, stitches
# accepted in this pass); attempt 0 reports the start of a pass.
StitchCallback = Callable[[int, int, int, float, int], None]
# (layers generated, centres covered, eligible centres).
LayerCallback = Callable[[int, int, int], None]
# (phase, done, total, info); phase is "layers" or "stitching".
ProgressCallback = Callable[[str, int, int, str], None]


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
    # Energy minimised by the placement step: the 2010 energy, or the
    # 2007 Table 1 energy with stitching="2007".
    energy: float | None = None
    # placement="colgen" only: proven lower bound on the 2010 energy
    # over all overlap-free candidate sets.
    lower_bound: float | None = None

    def save(self, path: str | Path) -> None:
        Image.fromarray(
            np.clip(self.image, 0, 255).astype(np.uint8), "RGB"
        ).save(path)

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
        iterations: int = -1,
        seed: int | None = None,
        max_iterations: int | None = None,
        grout_colour: tuple[int, int, int] = (40, 40, 40),
        gap_weight: float = 1.0,
        max_layers: int | None = None,
        orientation_neighborhood: Literal[
            "paper", "grid4", "ring", "grid"
        ] = "grid4",
        stitching: Literal["2010", "2007"] | None = None,
        edge_weight: float | None = None,
        min_tile_visibility: float = 0.5,
        seed_from_uncovered: bool = True,
        placement: Literal["lns", "colgen", "stitch"] | None = None,
        orientation_slack: int = 0,
        lns_window: int | None = None,
        lns_time_limit: float = 5.0,
        max_sweeps: int | None = None,
        workers: int | None = None,
        colgen_block: int | None = None,
        colgen_pricing_time_limit: float = 20.0,
        colgen_max_iterations: int | None = None,
        colgen_max_time: float | None = None,
        variant: Literal["2010", "2007"] | None = None,
        gradient_weight: float | None = None,
    ) -> None:
        """Mosaic generator.

        ``stitching="2010"`` (default) follows Liu, Veksler, Juan (2010):
        overlapping candidate layers and stitching with the energy of
        Eq. (4). ``stitching="2007"`` follows the EMMCVPR 2007 paper for
        the packing step: disjoint candidate layers, stitching with the
        gap-area energy of Table 1 and acceptance on Eq. (12), where
        ``edge_weight`` is ``wg``. ``variant``/``gradient_weight`` are
        aliases for ``stitching``/``edge_weight``. The orientation step is
        the same for both variants.

        By default tiles are placed directly by window LNS over the 2010
        energy (``placement="lns"``), without layers. Use
        ``placement="stitch"`` for the 2010/2007 layer-and-cut pipeline
        (required for ``stitching="2007"``), or ``placement="colgen"``
        for column generation with a lower bound.

        ``MosaicCuts(variant="2007")`` also selects ``placement="stitch"``
        (the remote-side API had no ``placement`` argument), while
        ``stitching="2007"`` asks for it explicitly. The 2007 edge weight
        defaults to 0.015 with either alias.
        """
        if stitching is not None and stitching not in ("2010", "2007"):
            raise ValueError("stitching must be '2010' or '2007'")
        if variant is not None and variant not in ("2010", "2007"):
            raise ValueError("variant must be '2010' or '2007'")
        if (
            stitching is not None
            and variant is not None
            and stitching != variant
        ):
            raise ValueError(
                "stitching and variant are aliases; give only one"
            )
        effective_stitching = stitching or variant or "2010"

        if placement is None:
            # The 2007 variant alias also selects the layer pipeline when
            # no explicit placement was requested (remote compatibility).
            if variant == "2007":
                effective_placement = "stitch"
            else:
                effective_placement = "lns"
        else:
            effective_placement = placement

        if tile_size < 2:
            raise ValueError("tile_size must be at least 2")
        if orientations < 2:
            raise ValueError("orientations must be at least 2")
        if not 0.0 <= min_tile_visibility <= 1.0:
            raise ValueError("min_tile_visibility must be in [0, 1]")
        if effective_placement not in ("lns", "colgen", "stitch"):
            raise ValueError(
                "placement must be 'lns', 'colgen' or 'stitch'"
            )
        if effective_placement != "stitch" and effective_stitching == "2007":
            raise ValueError(
                f"placement='{effective_placement}' minimises the 2010 energy; "
                "use placement='stitch' with stitching='2007'"
            )
        if orientation_neighborhood not in (
            "paper", "grid4", "ring", "grid"
        ):
            raise ValueError(
                "orientation_neighborhood must be 'paper', 'grid4', "
                "'ring' or 'grid'"
            )
        if colgen_block is not None and colgen_block < 1:
            raise ValueError("colgen_block must be positive")
        if colgen_max_iterations is not None and colgen_max_iterations < 1:
            raise ValueError("colgen_max_iterations must be at least 1")
        if orientation_slack < 0:
            raise ValueError("orientation_slack must be non-negative")
        if lns_window is not None and lns_window < min_window(tile_size):
            raise ValueError(
                "lns_window must be at least sqrt(2) * tile_size = "
                f"{min_window(tile_size)}"
            )

        # One default (the 2007 paper's wg on unit intensities) whichever
        # alias is used; the remote side measured wg = 1 on Starry
        # (REVIEWS.md, T10), which stays available explicitly.
        weight = edge_weight if edge_weight is not None else gradient_weight
        if (
            edge_weight is not None
            and gradient_weight is not None
            and edge_weight != gradient_weight
        ):
            raise ValueError(
                "edge_weight and gradient_weight are aliases; give only one"
            )
        resolved_weight = 0.015 if weight is None else float(weight)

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
        self.stitching = effective_stitching
        self.variant = effective_stitching
        self.edge_weight = resolved_weight
        self.gradient_weight = resolved_weight
        self.min_tile_visibility = min_tile_visibility
        self.seed_from_uncovered = seed_from_uncovered
        self.placement = effective_placement
        self.orientation_slack = orientation_slack
        self.lns_window = lns_window
        self.lns_time_limit = lns_time_limit
        self.max_sweeps = max_sweeps
        self.workers = workers
        self.colgen_block = colgen_block
        self.colgen_pricing_time_limit = colgen_pricing_time_limit
        self.colgen_max_iterations = colgen_max_iterations
        self.colgen_max_time = colgen_max_time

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

        gradient = unit_gradient(image)
        data_costs = compute_data_costs(
            image,
            gradient,
            self.tile_size,
            self.orientations,
            self.alignment_weight,
            self.avoidance_weight,
        )

        if progress:
            with Progress() as progress_bar:
                task = progress_bar.add_task("Generating mosaic", total=4)
                orientation_task = progress_bar.add_task(
                    "Optimizing orientations",
                    total=(
                        self.iterations * self.orientations
                        if self.iterations > 0
                        else self.orientations
                    ),
                    visible=True,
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
                stitch_task = progress_bar.add_task(
                    "Generating candidate layers"
                    if self.placement == "stitch"
                    else "Placing tiles",
                    total=None,
                )

                def layer_callback(
                    layer_count: int, covered: int, eligible: int
                ) -> None:
                    progress_bar.update(
                        stitch_task,
                        completed=covered,
                        total=eligible,
                        description=(
                            f"Generating candidate layers: {layer_count} "
                            f"layers, {covered}/{eligible} centres covered"
                        ),
                    )

                def stitch_callback(
                    pass_index: int,
                    attempt: int,
                    pass_length: int,
                    energy: float,
                    accepted: int,
                ) -> None:
                    progress_bar.update(
                        stitch_task,
                        completed=attempt,
                        total=pass_length,
                        description=(
                            f"Stitching pass {pass_index + 1}, "
                            f"layer {attempt}/{pass_length}: "
                            f"energy {energy:.6g} ({accepted} accepted)"
                        ),
                    )

                def placement_callback(
                    sweep: int, solved: int, windows: int, energy: float
                ) -> None:
                    progress_bar.update(
                        stitch_task,
                        completed=solved,
                        total=windows,
                        description=(
                            f"Placement sweep {sweep + 1}, "
                            f"window {solved}/{windows}: energy {energy:.6g}"
                        ),
                    )

                colgen_task = progress_bar.add_task(
                    "Column generation", total=None, visible=False
                )

                def colgen_callback(
                    iteration: int, value: float, bound: float, energy: float
                ) -> None:
                    progress_bar.update(
                        colgen_task,
                        visible=True,
                        description=(
                            f"Column generation iteration {iteration}: "
                            f"LP {value:.6g}, bound {bound:.6g}, energy "
                            f"{energy:.6g} (gap "
                            f"{(energy - bound) / max(abs(energy), 1e-12):.3%})"
                        ),
                    )

                mosaic, tiles, energy, lower_bound = self._pack(
                    image, field, data_costs, gradient,
                    stitch_callback=stitch_callback,
                    layer_callback=layer_callback,
                    placement_callback=placement_callback,
                    colgen_callback=colgen_callback,
                    capture_stitching=capture_expansions,
                    stitching_frames=stitching_frames,
                )
                progress_bar.advance(task)
                progress_bar.advance(task)
        else:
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
            mosaic, tiles, energy, lower_bound = self._pack(
                image,
                field,
                data_costs,
                gradient,
                capture_stitching=capture_expansions,
                stitching_frames=stitching_frames,
            )

        result = MosaicResult(
            image=mosaic,
            orientation_field=field,
            tiles=tiles,
            expansion_frames=tuple(expansion_frames),
            stitching_frames=tuple(stitching_frames),
            energy=energy,
            lower_bound=lower_bound,
        )
        if gif_path is not None:
            if not expansion_frames:
                raise ValueError(
                    "capture_expansions must be enabled when gif_path is provided"
                )
            result.save_expansion_gif(gif_path, gif_duration_ms)
        return result

    def _pack(
        self,
        image: np.ndarray,
        field: np.ndarray,
        data_costs: np.ndarray | None = None,
        gradient: np.ndarray | None = None,
        stitch_callback: StitchCallback | None = None,
        layer_callback: LayerCallback | None = None,
        placement_callback: PlacementCallback | None = None,
        colgen_callback: ColgenCallback | None = None,
        capture_stitching: bool = False,
        stitching_frames: list[np.ndarray] | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[np.ndarray, tuple[Tile, ...], float, float | None]:
        """Rendered mosaic, kept tiles, placement energy and lower bound.

        ``progress_callback(phase, done, total, info)`` reports layer and
        stitching progress for ``placement="stitch"``.
        """
        if gradient is None and (data_costs is None or self.stitching == "2007"):
            gradient = unit_gradient(image)
        if data_costs is None:
            data_costs = compute_data_costs(
                image,
                gradient,
                self.tile_size,
                self.orientations,
                self.alignment_weight,
                self.avoidance_weight,
            )
        if self.placement == "stitch":
            xs, ys, labels, energy = self._stitch(
                field,
                data_costs,
                gradient,
                stitch_callback,
                layer_callback,
                image=image,
                capture_stitching=capture_stitching,
                stitching_frames=stitching_frames,
                progress_callback=progress_callback,
            )
            lower_bound = None
        else:
            options = dict(
                gap_weight=self.gap_weight,
                min_visibility=self.min_tile_visibility,
                orientation_slack=self.orientation_slack,
                window=self.lns_window,
                time_limit=self.lns_time_limit,
                max_sweeps=self.max_sweeps,
                workers=self.workers,
                callback=placement_callback,
            )
            if self.placement == "colgen":
                placement = place_tiles_colgen(
                    field, data_costs, self.tile_size, self.orientations,
                    self.smoothness_weight,
                    block=self.colgen_block,
                    pricing_time_limit=self.colgen_pricing_time_limit,
                    max_iterations=self.colgen_max_iterations,
                    max_time=self.colgen_max_time,
                    colgen_callback=colgen_callback,
                    **options,
                )
            else:
                placement = place_tiles(
                    field, data_costs, self.tile_size, self.orientations,
                    self.smoothness_weight, **options,
                )
            xs, ys, labels = placement.xs, placement.ys, placement.labels
            energy, lower_bound = placement.energy, placement.lower_bound
        mosaic, tiles = self._render_tiles(image, xs, ys, labels)
        return mosaic, tiles, energy, lower_bound

    def _stitch(
        self,
        field: np.ndarray,
        data_costs: np.ndarray,
        gradient: np.ndarray,
        stitch_callback: StitchCallback | None,
        layer_callback: LayerCallback | None,
        image: np.ndarray | None = None,
        capture_stitching: bool = False,
        stitching_frames: list[np.ndarray] | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Layers + stitching (2010 §6.2); kept (centre x, centre y, label), energy."""
        height, width = field.shape
        callback = None
        if layer_callback is not None or progress_callback is not None:
            def callback(
                layer_count: int, covered: int, total: int
            ) -> None:
                if layer_callback is not None:
                    layer_callback(layer_count, covered, total)
                if progress_callback is not None:
                    progress_callback(
                        "layers", covered, total, f"{layer_count} layers"
                    )

        layers = generate_mosaic_layers(
            height,
            width,
            field,
            self.tile_size,
            self.orientations,
            seed=self.seed,
            max_layers=self.max_layers,
            seed_from_uncovered=self.seed_from_uncovered,
            min_visibility=self.min_tile_visibility,
            disjoint=self.stitching == "2007",
            callback=callback,
        )

        if not layers:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty, 0.0

        gap_weight = self.gap_weight
        rng = np.random.default_rng(self.seed)
        current = layers[int(rng.integers(len(layers)))]
        remaining_layers = list(layers)
        max_iterations = (
            self.max_iterations
            if self.max_iterations is not None
            else float("inf")
        )

        if self.stitching == "2007":
            weight = self.edge_weight

            def stitch(vc: MosaicLayer, vi: MosaicLayer) -> MosaicLayer:
                return stitch_mosaic_layers_2007(
                    vc, vi, height, width, self.tile_size,
                    self.orientations, gradient, edge_weight=weight,
                )

            def energy(tiles: tuple[Tile, ...]) -> float:
                return gap_energy(
                    tiles, gradient, self.tile_size, self.orientations,
                    weight,
                )
        else:
            def stitch(vc: MosaicLayer, vi: MosaicLayer) -> MosaicLayer:
                return stitch_mosaic_layers(
                    vc, vi, height, width, self.tile_size,
                    self.orientations, data_costs,
                    gap_weight=gap_weight,
                    smoothness_weight=self.smoothness_weight,
                )

            def energy(tiles: tuple[Tile, ...]) -> float:
                return mosaic_energy(
                    tiles, data_costs, self.tile_size, self.orientations,
                    self.smoothness_weight, gap_weight=gap_weight,
                )

        finite_max = bool(np.isfinite(max_iterations))
        progress_total = (
            int(max_iterations) if finite_max else max(1, len(layers))
        )

        stitching_attempts = 0
        total_accepted = 0
        current_energy = energy(current.tiles)

        def report_progress(final: bool = False) -> None:
            if progress_callback is None:
                return
            if finite_max:
                # The budget is the total; a converged loop still ends at
                # done == max_iterations, as the remote progress bar did.
                done = progress_total if final else stitching_attempts
                total = progress_total
                converged = final and stitching_attempts < progress_total
            elif final:
                done = total = max(1, stitching_attempts)
                converged = True
            else:
                # Unlimited budget: the total grows by one pass of
                # ``len(layers)`` stitches until a pass improves nothing.
                done = stitching_attempts
                total = (pass_index + 1) * len(remaining_layers)
                converged = False
            status = ", converged" if converged else ""
            progress_callback(
                "stitching",
                done,
                total,
                f"energy {current_energy:.1f}, {total_accepted} accepted, "
                f"{len(current.tiles)} tiles{status}",
            )

        pass_index = 0
        while stitching_attempts < max_iterations:
            rng.shuffle(remaining_layers)
            accepted = 0
            if finite_max:
                pass_length = int(min(
                    len(remaining_layers),
                    max_iterations - stitching_attempts,
                ))
            else:
                pass_length = len(remaining_layers)
            if stitch_callback is not None:
                stitch_callback(
                    pass_index, 0, pass_length, current_energy, accepted
                )
            for attempt, incoming in enumerate(
                remaining_layers[:pass_length], start=1
            ):
                candidate = stitch(current, incoming)
                stitching_attempts += 1
                candidate_energy = energy(candidate.tiles)
                if candidate_energy < current_energy:
                    current = candidate
                    current_energy = candidate_energy
                    accepted += 1
                    total_accepted += 1
                    if capture_stitching and image is not None:
                        frame, _ = self._render_tiles(
                            image, *current.arrays
                        )
                        if stitching_frames is not None:
                            stitching_frames.append(
                                np.clip(frame, 0, 255).astype(np.uint8)
                            )
                if stitch_callback is not None:
                    stitch_callback(
                        pass_index, attempt, pass_length, current_energy,
                        accepted,
                    )
                report_progress()
            if not accepted:
                break
            pass_index += 1
        report_progress(final=True)
        return (*current.arrays, current_energy)

    def _render_tiles(
        self,
        image: np.ndarray,
        xs: np.ndarray,
        ys: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[np.ndarray, tuple[Tile, ...]]:
        """Each tile takes the mean colour of its in-image pixels."""
        height, width = image.shape[:2]
        index, _ = tile_index_map(
            height, width, xs, ys, labels, self.tile_size, self.orientations
        )
        covered = index >= 0
        count = len(xs)
        pixels = np.bincount(index[covered], minlength=count)
        image_float = image.astype(np.float32, copy=False)
        colours = np.stack(
            [
                np.bincount(
                    index[covered],
                    weights=image_float[..., channel][covered],
                    minlength=count,
                )
                for channel in range(3)
            ],
            axis=1,
        ) / np.maximum(pixels, 1)[:, None]

        output = np.empty(image.shape, dtype=np.float32)
        output[:] = np.asarray(self.grout_colour, dtype=np.float32)
        output[covered] = colours[index[covered]]
        selected = tuple(
            Tile(int(x), int(y), int(label), tuple(colour))
            for x, y, label, colour, area in zip(
                xs, ys, labels, colours.tolist(), pixels.tolist()
            )
            if area > 0
        )
        return output, selected
