"""Tile placement by column generation (block Dantzig-Wolfe), with a bound.

The image is cut into square blocks; each candidate belongs to the
block holding its centre. A column is a pattern: an overlap-free set of
one block's candidates, costing its exact energy inside the block (data
cost minus gap weight, plus smoothness between its own tiles). The
master picks one pattern per block, with one row per pixel clique that
candidates of two or more blocks can cover (at most one kept) and
``z_e >= x_a + x_b - 1`` for each smoothness pair across blocks, so
with integer patterns its objective is the 2010 energy.

Pricing solves one MILP per block (in parallel) at tile prices given by
the master duals. Its dual bounds give a Lagrangian lower bound, valid
at any duals, on the energy of every overlap-free candidate set: the
result carries a certified optimality gap. Duals are smoothed towards
the best-bound duals (Wentges). The window search (``place_tiles``)
runs first and seeds one pattern per block. Generation stops when the
master LP and the bound meet within ``GAP_TOLERANCE``, or at the
iteration or time cap; the master is then solved in integers over the
generated patterns, and the window search polishes the better of the
two solutions, so the result is never worse than ``place_tiles``.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix

from .placement import (
    Placement,
    PlacementCallback,
    _energy,
    _lns,
    _model,
    _Problem,
    _search,
    _solve_model,
)

# (iteration, restricted master LP value, best lower bound, best energy).
ColgenCallback = Callable[[int, float, float, float], None]

# Weight of the best-bound duals when smoothing the master duals.
STABILISATION = 0.5
# Stop once the master LP is within this fraction of |LP| of the bound.
GAP_TOLERANCE = 1e-4
# Time limit of the final integer master, in seconds.
MASTER_TIME_LIMIT = 600.0


class _Master:
    """Blocks, linking rows and generated patterns of the master problem."""

    def __init__(self, problem: _Problem, height: int, width: int, block: int):
        count = len(problem.xs)
        per_row = (width + block - 1) // block
        cells, self.owner = np.unique(
            (problem.ys // block) * per_row + problem.xs // block,
            return_inverse=True,
        )
        order = np.argsort(self.owner, kind="stable")
        self.members = np.split(
            order, np.flatnonzero(np.diff(self.owner[order])) + 1
        )
        nothing = np.zeros(count, dtype=bool)
        self.models = []
        for cell, members in zip(cells, self.members):
            y, x = divmod(int(cell), per_row)
            box = (x * block, y * block, (x + 1) * block, (y + 1) * block)
            # Nothing kept: every candidate allowed, linear cost = cost.
            self.models.append(_model(problem, members, box, nothing)[1:])

        # Pixel cliques of the whole image; those spanning two or more
        # blocks link them (the others are inside a block's model).
        *_, row_ptr, columns = _model(
            problem, np.arange(count), (0, 0, width, height), nothing
        )
        starts = row_ptr[:-1]
        if len(starts):
            owners = self.owner[columns]
            spanning = np.minimum.reduceat(owners, starts) != np.maximum.reduceat(
                owners, starts
            )
        else:
            spanning = np.zeros(0, dtype=bool)
        entry_row = np.repeat(np.arange(len(starts)), np.diff(row_ptr))
        keep = spanning[entry_row]
        self.cliques = int(spanning.sum())
        clique_row = (np.cumsum(spanning) - 1)[entry_row[keep]]
        clique_tile = columns[keep]

        # Smoothness pairs across blocks.
        source = np.repeat(np.arange(count), np.diff(problem.indptr))
        across = (
            (source < problem.neighbours)
            & ~problem.overlap
            & (self.owner[source] != self.owner[problem.neighbours])
        )
        pair_a = source[across]
        pair_b = problem.neighbours[across]
        self.pair_w = problem.weight[across]
        pairs = len(self.pair_w)
        self.rows = self.cliques + pairs
        pair_row = self.cliques + np.arange(pairs)
        # Tile -> linking rows holding it.
        self.tile_rows = csr_matrix(
            (
                np.ones(len(clique_tile) + 2 * pairs),
                (
                    np.concatenate([clique_tile, pair_a, pair_b]),
                    np.concatenate([clique_row, pair_row, pair_row]),
                ),
            ),
            shape=(count, self.rows),
        )

        self.column_block: list[int] = []
        self.column_tiles: list[np.ndarray] = []
        self.column_cost: list[float] = []
        self.column_rows: list[np.ndarray] = []
        self.column_values: list[np.ndarray] = []
        self.seen: set[tuple[int, bytes]] = set()

    @property
    def blocks(self) -> int:
        return len(self.members)

    def cost(self, block: int, kept: np.ndarray) -> float:
        """Energy of a block pattern (kept mask over the block's members)."""
        linear, pair_a, pair_b, pair_w, _, _ = self.models[block]
        return float(linear[kept].sum() + pair_w[kept[pair_a] & kept[pair_b]].sum())

    def add(self, block: int, kept: np.ndarray) -> bool:
        """Add a pattern unless already generated; True when added."""
        local = np.flatnonzero(kept)
        key = (block, local.tobytes())
        if key in self.seen:
            return False
        self.seen.add(key)
        tiles = self.members[block][local]
        rows, values = np.unique(self.tile_rows[tiles].indices, return_counts=True)
        self.column_block.append(block)
        self.column_tiles.append(tiles)
        self.column_cost.append(self.cost(block, kept))
        self.column_rows.append(rows)
        self.column_values.append(values.astype(np.float64))
        return True

    def _matrices(self):
        patterns = len(self.column_block)
        pairs = len(self.pair_w)
        lengths = [len(rows) for rows in self.column_rows]
        linking = csr_matrix(
            (
                np.concatenate(self.column_values + [-np.ones(pairs)]),
                (
                    np.concatenate(self.column_rows + [self.cliques + np.arange(pairs)]),
                    np.concatenate(
                        [np.repeat(np.arange(patterns), lengths), patterns + np.arange(pairs)]
                    ),
                ),
            ),
            shape=(self.rows, patterns + pairs),
        )
        convexity = csr_matrix(
            (
                np.ones(patterns),
                (np.asarray(self.column_block), np.arange(patterns)),
            ),
            shape=(self.blocks, patterns + pairs),
        )
        objective = np.concatenate([np.asarray(self.column_cost), self.pair_w])
        return objective, linking, convexity

    def relax(self) -> tuple[float, np.ndarray, np.ndarray]:
        """Restricted master LP: value, linking duals (<= 0), block duals."""
        objective, linking, convexity = self._matrices()
        result = linprog(
            objective,
            A_ub=linking if self.rows else None,
            b_ub=np.ones(self.rows) if self.rows else None,
            A_eq=convexity,
            b_eq=np.ones(self.blocks),
            bounds=(0.0, 1.0),
            method="highs",
        )
        if result.status != 0:
            raise RuntimeError(f"master LP failed: {result.message}")
        duals = result.ineqlin.marginals if self.rows else np.zeros(0)
        return float(result.fun), duals, result.eqlin.marginals

    def prices(self, duals: np.ndarray) -> np.ndarray:
        """Price per tile: minus the duals of its linking rows."""
        return self.tile_rows @ (-duals)

    def price(
        self, block: int, prices: np.ndarray, time_limit: float
    ) -> tuple[np.ndarray | None, float]:
        """Best pattern of ``block`` at ``prices``, and a bound (<= 0) on it."""
        linear, pair_a, pair_b, pair_w, row_ptr, columns = self.models[block]
        kept, bound = _solve_model(
            linear + prices[self.members[block]], pair_a, pair_b, pair_w,
            row_ptr, columns, time_limit,
        )
        # The empty pattern costs 0.
        return kept, min(0.0, bound)

    def lagrangian(self, duals: np.ndarray, bounds: list[float]) -> float:
        """Lower bound at linking duals ``duals`` (z_e in [0, 1])."""
        return float(
            duals.sum()
            + sum(bounds)
            + np.minimum(0.0, self.pair_w + duals[self.cliques:]).sum()
        )

    def integer(self, count: int, time_limit: float) -> np.ndarray | None:
        """Kept mask of the integer master over generated patterns."""
        objective, linking, convexity = self._matrices()
        patterns = len(self.column_block)
        constraints = [LinearConstraint(convexity, 1.0, 1.0)]
        if self.rows:
            constraints.append(LinearConstraint(linking, -np.inf, 1.0))
        result = milp(
            objective,
            integrality=np.concatenate(
                [np.ones(patterns), np.zeros(len(self.pair_w))]
            ),
            bounds=Bounds(0.0, 1.0),
            constraints=constraints,
            options={"time_limit": time_limit},
        )
        if result.x is None:
            return None
        kept = np.zeros(count, dtype=bool)
        for column in np.flatnonzero(result.x[:patterns] > 0.5):
            kept[self.column_tiles[column]] = True
        return kept


def place_tiles_colgen(
    field: np.ndarray,
    data_costs: np.ndarray,
    tile_size: int,
    orientations: int,
    smoothness_weight: float,
    gap_weight: float = 1.0,
    min_visibility: float = 0.5,
    orientation_slack: int = 0,
    window: int | None = None,
    time_limit: float = 5.0,
    max_sweeps: int | None = None,
    workers: int | None = None,
    block: int | None = None,
    pricing_time_limit: float = 20.0,
    max_iterations: int | None = None,
    max_time: float | None = None,
    callback: PlacementCallback | None = None,
    colgen_callback: ColgenCallback | None = None,
) -> Placement:
    """``place_tiles``, then column generation; the result has ``lower_bound``.

    ``window`` to ``max_sweeps`` and ``callback`` configure the window
    search (see ``place_tiles``). ``block`` is the block side in pixels
    (default: the window side); ``pricing_time_limit`` bounds each block
    pricing solve in seconds; ``max_iterations`` and ``max_time`` (in
    seconds) cap the generation loop. ``colgen_callback`` is called
    after each iteration.
    """
    if block is not None and block < 1:
        raise ValueError("block must be positive")
    height, width = field.shape
    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        search = _lns(
            pool, field, data_costs, tile_size, orientations,
            smoothness_weight, gap_weight, min_visibility, orientation_slack,
            window, time_limit, max_sweeps, callback,
        )
        problem = search.problem
        count = len(problem.xs)
        if count == 0:
            return search.placement(lower_bound=0.0)
        master = _Master(problem, height, width, block or search.size)
        for index, members in enumerate(master.members):
            master.add(index, np.zeros(len(members), dtype=bool))
            master.add(index, search.selected[members])

        start = time.monotonic()
        best_bound = -np.inf
        centre: np.ndarray | None = None
        iteration = 0
        while max_iterations is None or iteration < max_iterations:
            value, master_duals, block_duals = master.relax()
            duals = (
                master_duals
                if centre is None
                else STABILISATION * centre + (1.0 - STABILISATION) * master_duals
            )
            prices = master.prices(duals)
            priced = list(pool.map(
                lambda index: master.price(index, prices, pricing_time_limit),
                range(master.blocks),
            ))
            bound = master.lagrangian(duals, [b for _, b in priced])
            if bound > best_bound:
                best_bound, centre = bound, duals
            # Keep patterns with negative reduced cost at the master duals.
            master_prices = master.prices(master_duals)
            added = 0
            for index, (kept, _) in enumerate(priced):
                if kept is None:
                    continue
                tiles = master.members[index][kept]
                reduced = (
                    master.cost(index, kept)
                    + master_prices[tiles].sum()
                    - block_duals[index]
                )
                if reduced < -1e-6:
                    added += master.add(index, kept)
            iteration += 1
            if colgen_callback is not None:
                colgen_callback(iteration, value, best_bound, search.energy)
            if value - best_bound <= GAP_TOLERANCE * abs(value):
                break
            if added == 0:
                if duals is master_duals:
                    break
                # Mispricing: price at the master duals next.
                centre = master_duals
            if max_time is not None and time.monotonic() - start > max_time:
                break

        kept = master.integer(count, MASTER_TIME_LIMIT)
        if kept is not None:
            energy = _energy(problem, kept)
            if energy < search.energy:
                search.selected, search.energy = kept, energy
        search.selected, search.energy, search.sweep = _search(
            pool, problem, search.selected, search.energy, search.size,
            search.sweep, time_limit, max_sweeps, callback,
        )
    return search.placement(lower_bound=best_bound)
