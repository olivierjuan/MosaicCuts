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
    smoothness_weight: float = 1.0
    iterations: int = 5
    seed: int | None = None
    json: bool = False
    gif: Path | None = None
    gif_duration: int = 100
    gif_expansions: Path | None = None
    max_iterations: int | None = None
    gap_weight: float = 1.0
    max_layers: int | None = None
    orientation_neighborhood: Literal["paper", "ring", "grid"] = "ring"
    variant: Literal["2010", "2007"] = "2007"
    gradient_weight: float = 1.0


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
        variant=config.variant,
        gradient_weight=config.gradient_weight,
    )
    console = Console()

    result = engine.render(
        config.input,
        progress=not config.json,
        capture_expansions=(
            config.gif is not None or config.gif_expansions is not None
        ),
        gif_path=config.gif,
        gif_duration_ms=config.gif_duration,
    )
    result.save(config.output)
    if config.gif is not None:
        result.save_stitching_gif(
            config.gif,
            duration_ms=config.gif_duration,
        )
    if config.gif_expansions is not None:
        result.save_expansion_gif(
            config.gif_expansions,
            duration_ms=config.gif_duration,
        )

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
