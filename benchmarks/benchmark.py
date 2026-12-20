import argparse
import csv
import time

import numpy as np

from mosaiccuts import MosaicCuts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--tile-size", type=int, default=8)
    parser.add_argument("--orientations", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    rows: list[dict[str, int | float | str]] = []
    for size in args.sizes:
        image = np.zeros((size, size, 3), dtype=np.uint8)
        image[:, size // 2 :, 0] = 220

        for method in ("layers", "direct"):
            started = time.perf_counter()
            result = MosaicCuts(
                tile_size=args.tile_size,
                orientations=args.orientations,
                seed=args.seed,
                packing_method=method,
            ).render(image)
            elapsed = time.perf_counter() - started
            row = {
                "method": method,
                "size": size,
                "tiles": len(result.tiles),
                "time_seconds": round(elapsed, 6),
            }
            rows.append(row)
            print(
                f"{method} "
                f"size={size} "
                f"tiles={len(result.tiles)} "
                f"time={elapsed:.3f}s"
            )

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=("method", "size", "tiles", "time_seconds"),
            )
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
