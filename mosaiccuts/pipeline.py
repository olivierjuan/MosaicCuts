from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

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
    # Energy minimised by the placement step: the 2010 energy, or the
    # 2007 Table 1 energy with stitching="2007".
    energy: float | None = None
    # placement="colgen" only: proven lower bound on the 2010 energy
    # over all overlap-free candidate sets.
    lower_bound: float | None = None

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
        # -1 (default): alpha-expansion until convergence.
        iterations: int = -1,
        seed: int | None = None,
        # Stitching budget. None (default): stop after a full pass over
        # the layers brings no improvement (2010 §6.2.2), without a cap.
        max_iterations: int | None = None,
        grout_colour: tuple[int, int, int] = (40, 40, 40),
        # Paper Eq. (4)/(15) coefficient: a tile costs D_p(phi*_p) to
        # keep and gap_weight to remove. The literal 1.0 is small
        # against D_p on textured images, so most tiles are pruned;
        # that is the paper energy, not a bug. Use a larger value
        # only as a deliberate, documented departure.
        gap_weight: float = 1.0,
        max_layers: int | None = None,
        # "grid4" (default): 4-connected pixel grid (2007 paper);
        # "paper": Euclidean disk dist <= sqrt(2)*tSize (2010 §5.2),
        # about tSize^2 * pi neighbours per pixel, far slower.
        orientation_neighborhood: Literal["paper", "grid4"] = "grid4",
        # "2010": Eq. (15)/(16) with D_p, gap_weight and V_pq;
        # "2007": Table 1, gap area plus edge_weight * tile gradient.
        stitching: Literal["2010", "2007"] = "2010",
        # 2007 paper w_g, used only by stitching="2007".
        edge_weight: float = 0.015,
        # Minimum fraction of a tile's area inside the image for its
        # centre to be a candidate: 0 allows any clipped tile, 1 only
        # tiles entirely inside. The papers leave borders unspecified.
        min_tile_visibility: float = 0.5,
        # True (default): each candidate layer starts from a centre no
        # layer covers yet, which needs far fewer layers. False: from
        # any pixel, uniformly, as in 2010 §6.2.1.
        seed_from_uncovered: bool = True,
        # "lns" (default): window MILP search over the 2010 energy,
        # without layers (see placement.py). "colgen": lns, then
        # column generation over image blocks, which can only improve
        # it and proves a lower bound (see colgen.py); slow. "stitch":
        # candidate layers and graph-cut stitching (2010 §6.2), needed
        # for stitching="2007".
        placement: Literal["lns", "colgen", "stitch"] = "lns",
        # lns and colgen: candidate labels phi*_p + d for |d| <= slack; 0
        # keeps the orientation field fixed, 1 or more also optimises
        # orientations jointly with placement.
        orientation_slack: int = 0,
        # lns and colgen: window side in pixels (None: see
        # placement.default_window), per window solve time limit in
        # seconds, sweep cap (None: until a sweep gains less than
        # 0.01%) and solver threads (None: CPUs).
        lns_window: int | None = None,
        lns_time_limit: float = 5.0,
        max_sweeps: int | None = None,
        workers: int | None = None,
        # colgen only: block side in pixels (None: the lns window),
        # time limit per block pricing solve in seconds, and caps on
        # generation iterations and seconds (None: until the bound
        # meets the master LP within 0.01%).
        colgen_block: int | None = None,
        colgen_pricing_time_limit: float = 20.0,
        colgen_max_iterations: int | None = None,
        colgen_max_time: float | None = None,
    ) -> None:
        if tile_size < 2:
            raise ValueError("tile_size must be at least 2")
        if orientations < 2:
            raise ValueError("orientations must be at least 2")
        if not 0.0 <= min_tile_visibility <= 1.0:
            raise ValueError("min_tile_visibility must be in [0, 1]")
        if stitching not in ("2010", "2007"):
            raise ValueError("stitching must be '2010' or '2007'")
        if placement not in ("lns", "colgen", "stitch"):
            raise ValueError("placement must be 'lns', 'colgen' or 'stitch'")
        if placement != "stitch" and stitching == "2007":
            raise ValueError(
                f"placement='{placement}' minimises the 2010 energy; "
                "use placement='stitch' with stitching='2007'"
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
        self.stitching = stitching
        self.edge_weight = edge_weight
        self.min_tile_visibility = min_tile_visibility
        self.seed_from_uncovered = seed_from_uncovered
        self.placement = placement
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
                )
                progress_bar.advance(task)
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
            mosaic, tiles, energy, lower_bound = self._pack(
                image, field, data_costs, gradient
            )

        result = MosaicResult(
            mosaic,
            field,
            tiles,
            tuple(expansion_frames),
            energy,
            lower_bound,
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
    ) -> tuple[np.ndarray, tuple[Tile, ...], float, float | None]:
        """Rendered mosaic, kept tiles, placement energy and lower bound."""
        if gradient is None:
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
                field, data_costs, gradient, stitch_callback, layer_callback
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Layers + stitching (2010 §6.2); kept (centre x, centre y, label), energy."""
        height, width = field.shape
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
            callback=layer_callback,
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
            def stitch(vc: MosaicLayer, vi: MosaicLayer) -> MosaicLayer:
                return stitch_mosaic_layers_2007(
                    vc, vi, height, width, self.tile_size,
                    self.orientations, gradient, self.edge_weight,
                )

            def energy(tiles: tuple[Tile, ...]) -> float:
                return gap_energy(
                    tiles, gradient, self.tile_size, self.orientations,
                    self.edge_weight,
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

        stitching_attempts = 0
        current_energy = energy(current.tiles)
        pass_index = 0
        while stitching_attempts < max_iterations:
            rng.shuffle(remaining_layers)
            accepted = 0
            # A pass cut short by max_iterations reports its real length.
            pass_length = int(min(
                len(remaining_layers), max_iterations - stitching_attempts
            ))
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
                if stitch_callback is not None:
                    stitch_callback(
                        pass_index, attempt, pass_length, current_energy,
                        accepted,
                    )
            if not accepted:
                break
            pass_index += 1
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
        colours = np.stack(
            [
                np.bincount(
                    index[covered],
                    weights=image[..., channel][covered],
                    minlength=count,
                )
                for channel in range(3)
            ],
            axis=1,
        ) / np.maximum(pixels, 1)[:, None]

        output = np.empty_like(image)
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
