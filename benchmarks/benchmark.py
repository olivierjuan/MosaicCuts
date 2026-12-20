import argparse
import time

import numpy as np

from mosaiccuts import MosaicCuts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--tile-size", type=int, default=8)
    parser.add_argument("--orientations", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    image = np.zeros(
        (args.size, args.size, 3),
        dtype=np.uint8,
    )
    image[:, args.size // 2 :, 0] = 220

    for method in ("layers", "direct"):
        started = time.perf_counter()
        result = MosaicCuts(
            tile_size=args.tile_size,
            orientations=args.orientations,
            seed=args.seed,
            packing_method=method,
        ).render(image)
        elapsed = time.perf_counter() - started
        print(
            f"{method} "
            f"size={args.size} "
            f"tiles={len(result.tiles)} "
            f"time={elapsed:.3f}s"
        )


if __name__ == "__main__":
    main()
