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
    # -1: alpha-expansion until convergence.
    iterations: int = -1
    seed: int | None = None
    json: bool = False
    gif: Path | None = None
    gif_duration: int = 100
    # Stitching budget; None stops when a pass brings no improvement.
    max_iterations: int | None = None
    # Paper Eq. (4)/(15) coefficient; 1.0 is the literal value.
    gap_weight: float = 1.0
    max_layers: int | None = None
    # "grid4": 2007 paper; "paper": disk dist <= sqrt(2)*tSize (2010).
    orientation_neighborhood: Literal["paper", "grid4"] = "grid4"
    # "2010": Eq. (15)/(16); "2007": gap area + edge_weight * gradient.
    stitching: Literal["2010", "2007"] = "2010"
    # 2007 paper w_g (stitching="2007" only).
    edge_weight: float = 0.015
    # Minimum fraction of a tile inside the image (0: any, 1: inside).
    min_tile_visibility: float = 0.5
    # Start each layer from an uncovered centre (False: any pixel, 2010).
    seed_from_uncovered: bool = True
    # "lns": window MILP over the 2010 energy; "stitch": layers + cuts
    # (required for stitching="2007").
    placement: Literal["lns", "stitch"] = "lns"
    # lns: labels phi* +- slack per centre (0: orientation field fixed).
    orientation_slack: int = 0
    # lns: window side in pixels (None: about 200 candidate centres).
    lns_window: int | None = None
    # lns: time limit per window solve, in seconds.
    lns_time_limit: float = 5.0
    # lns: sweep cap; None stops when a sweep gains less than 0.01%.
    max_sweeps: int | None = None
    # lns: solver threads (None: all CPUs).
    workers: int | None = None


def main() -> None:
    config = tyro.cli(MosaicCutsConfig)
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
        edge_weight=config.edge_weight,
        min_tile_visibility=config.min_tile_visibility,
        seed_from_uncovered=config.seed_from_uncovered,
        placement=config.placement,
        orientation_slack=config.orientation_slack,
        lns_window=config.lns_window,
        lns_time_limit=config.lns_time_limit,
        max_sweeps=config.max_sweeps,
        workers=config.workers,
    )
    console = Console()

    result = engine.render(
        config.input,
        progress=not config.json,
        capture_expansions=config.gif is not None,
        gif_path=config.gif,
        gif_duration_ms=config.gif_duration,
    )
    result.save(config.output)

    if config.json:
        print(
            f'{{"output": "{config.output}", "tiles": {len(result.tiles)}, '
            f'"width": {result.image.shape[1]}, "height": {result.image.shape[0]}}}'
        )
        return

    table = Table(title="MosaicCuts")
    table.add_row("Output", str(config.output))
    table.add_row("Size", f"{result.image.shape[1]}x{result.image.shape[0]}")
    table.add_row("Tiles", str(len(result.tiles)))
    table.add_row("Orientations", str(config.orientations))
    table.add_row("Tile size", str(config.tile_size))
    console.print(table)
