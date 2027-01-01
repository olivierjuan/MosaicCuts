import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import tyro
from rich.console import Console
from rich.table import Table

from .pipeline import MosaicCuts


@dataclass
class MosaicCutsConfig:
    input: Path
    output: Path = Path("mosaic.png")
    tile_size: int = 30
    orientations: int = 32
    alignment_weight: float = -50.0
    avoidance_weight: float = 20.0
    smoothness_weight: float = 20.0
    # alpha-expansion passes; -1: until convergence.
    iterations: int = -1

    seed: int | None = None
    # Print a JSON summary (tiles, energy, lower bound) instead of a table.
    json: bool = False
    # GIF of the stitching when --placement stitch, else of the
    # orientation field.
    gif: Path | None = None
    # Frame duration of both GIFs, in milliseconds.
    gif_duration: int = 100
    # GIF of the orientation field after each alpha-expansion.
    gif_expansions: Path | None = None

    # Stitching budget (number of stitches); None stops when a pass
    # brings no improvement.
    max_iterations: int | None = None
    # Maximum number of candidate layers (None: all).
    max_layers: int | None = None

    # Paper Eq. (4)/(15) coefficient; 1.0 is the literal value.
    gap_weight: float = 1.0

    # "grid4": 2007 paper, calibrated for smoothness_weight=20;
    # "paper": disk dist <= sqrt(2)*tSize (2010), "ring"/"grid": sparse
    # ring / scaled 4-neighbourhood (use smoothness_weight=1).
    orientation_neighborhood: Literal[
        "paper", "grid4", "ring", "grid"
    ] = "grid4"
    # "2010" (default): Eq. (15)/(16); "2007": gap area + edge_weight *
    # gradient.
    stitching: Literal["2010", "2007"] | None = None
    # 2007 paper w_g (stitching="2007" only); default 0.015.
    edge_weight: float | None = None
    # Minimum fraction of a tile inside the image (0: any, 1: inside).
    min_tile_visibility: float = 0.5
    # Start each layer from an uncovered centre (False: any pixel, 2010).
    seed_from_uncovered: bool = True
    # "lns": window MILP over the 2010 energy; "colgen": lns, then
    # column generation with a proven lower bound (slow); "stitch":
    # layers + cuts (required for stitching="2007").
    placement: Literal["lns", "colgen", "stitch"] = "lns"
    # lns/colgen: labels phi* +- slack per centre (0: field fixed).
    orientation_slack: int = 0
    # lns/colgen: window side in pixels (None: automatic).
    lns_window: int | None = None
    # lns/colgen: time limit per window solve, in seconds.
    lns_time_limit: float = 5.0
    # lns/colgen: sweep cap; None stops when a sweep gains < 0.01%.
    max_sweeps: int | None = None
    # lns/colgen: solver threads (None: all CPUs).
    workers: int | None = None
    # colgen: block side in pixels (None: the lns window).
    colgen_block: int | None = None
    # colgen: time limit per block pricing solve, in seconds.
    colgen_pricing_time_limit: float = 20.0
    # colgen: iteration cap (None: until bound and LP meet within 0.01%).
    colgen_max_iterations: int | None = None
    # colgen: time cap on the generation loop, in seconds.
    colgen_max_time: float | None = None

    # Alias for --stitching; "2007" also selects --placement stitch.
    variant: Literal["2010", "2007"] | None = None
    # Alias for --edge-weight.
    gradient_weight: float | None = None


def main() -> None:
    config = tyro.cli(MosaicCutsConfig)
    # Both names of each alias reach the constructor, which applies the
    # defaults (2010, 0.015) and rejects a conflicting pair.
    placement = config.placement
    if config.variant == "2007" and placement == "lns":
        placement = "stitch"
    engine = MosaicCuts(
        tile_size=config.tile_size,
        orientations=config.orientations,
        alignment_weight=config.alignment_weight,
        avoidance_weight=config.avoidance_weight,
        smoothness_weight=config.smoothness_weight,
        iterations=config.iterations,
        seed=config.seed,
        max_iterations=config.max_iterations,
        gap_weight=config.gap_weight,
        max_layers=config.max_layers,
        orientation_neighborhood=config.orientation_neighborhood,
        stitching=config.stitching,
        variant=config.variant,
        edge_weight=config.edge_weight,
        gradient_weight=config.gradient_weight,
        min_tile_visibility=config.min_tile_visibility,
        seed_from_uncovered=config.seed_from_uncovered,
        placement=placement,
        orientation_slack=config.orientation_slack,
        lns_window=config.lns_window,
        lns_time_limit=config.lns_time_limit,
        max_sweeps=config.max_sweeps,
        workers=config.workers,
        colgen_block=config.colgen_block,
        colgen_pricing_time_limit=config.colgen_pricing_time_limit,
        colgen_max_iterations=config.colgen_max_iterations,
        colgen_max_time=config.colgen_max_time,
    )
    console = Console()

    capture = config.gif is not None or config.gif_expansions is not None
    result = engine.render(
        config.input,
        progress=not config.json,
        capture_expansions=capture,
    )
    stitch_pipeline = engine.placement == "stitch"
    if config.gif is not None and stitch_pipeline and not result.stitching_frames:
        raise ValueError(
            "no stitching frame was captured: no stitch improved the energy; "
            "use --gif-expansions for the orientation field"
        )
    result.save(config.output)
    if config.gif is not None:
        if result.stitching_frames:
            result.save_stitching_gif(
                config.gif,
                duration_ms=config.gif_duration,
            )
        elif result.expansion_frames:
            # Without a stitching step (default placement), --gif alone
            # saves the orientation field, as in the earlier local CLI.
            result.save_expansion_gif(
                config.gif,
                duration_ms=config.gif_duration,
            )
    if config.gif_expansions is not None:
        if result.expansion_frames:
            result.save_expansion_gif(
                config.gif_expansions,
                duration_ms=config.gif_duration,
            )

    if config.json:
        print(json.dumps({
            "output": str(config.output),
            "tiles": len(result.tiles),
            "width": result.image.shape[1],
            "height": result.image.shape[0],
            "energy": result.energy,
            "lower_bound": result.lower_bound,
        }))
        return

    table = Table(title="MosaicCuts")
    table.add_row("Output", str(config.output))
    table.add_row("Size", f"{result.image.shape[1]}x{result.image.shape[0]}")
    table.add_row("Tiles", str(len(result.tiles)))
    table.add_row("Orientations", str(config.orientations))
    table.add_row("Tile size", str(config.tile_size))
    if result.energy is not None:
        table.add_row("Energy", f"{result.energy:.6g}")
    if result.lower_bound is not None:
        gap = (result.energy - result.lower_bound) / max(
            abs(result.energy), 1e-12
        )
        table.add_row("Lower bound", f"{result.lower_bound:.6g} (gap {gap:.3%})")
    console.print(table)
