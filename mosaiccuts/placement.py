"""Direct tile placement by window MILP (large-neighbourhood search).

Minimises the 2010 energy (Eq. 15/16) over (centre, label) candidates
directly, without candidate layers or stitching. Each sweep tiles the
image with square windows and re-solves the candidates centred in one
window exactly (HiGHS through ``scipy.optimize.milp``), every other tile
staying fixed. Windows of the same checkerboard colour are at least
``sqrt(2) * tile_size`` apart, so no term links them and they are
solved in parallel. Successive sweeps shift the grid by half a window.

Candidates use label ``phi*_p + d`` for ``|d| <= orientation_slack``
(slack 0 keeps the orientation field fixed; larger values optimise
placement and orientation jointly). A candidate with
``D_p(label) >= gap_weight`` is dropped: smoothness terms are never
negative, so removing such a tile never raises the energy.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from ._jit import jit
from .energy import angle_distance_matrix
from .tiles import close_pairs, eligible_centres, get_tile_overlap_table

# (sweep index, windows solved in the sweep, windows in the sweep,
# current energy); 0 windows solved reports the start of a sweep.
PlacementCallback = Callable[[int, int, int, float], None]

# A sweep gaining less than this fraction of |energy| ends the search.
SWEEP_TOLERANCE = 1e-4

# Default window: about this many interacting candidate pairs (overlap
# or smoothness) per window, what window solve time follows. On starry_1
# (867x691, 32 labels) it picks 89 px for tile_size 30 and 99 px for
# tile_size 9, where 96 px beat 48 px (about 200 centres) at equal time.
WINDOW_PAIRS = 45000.0


def min_window(tile_size: int) -> int:
    """Smallest window keeping same-colour windows independent."""
    return int(np.ceil(np.sqrt(2.0) * tile_size))


def default_window(
    problem: _Problem, shape: tuple[int, int], tile_size: int
) -> int:
    """Window side holding about ``WINDOW_PAIRS`` interacting pairs."""
    # The symmetric CSR holds each pair twice.
    density = max(len(problem.neighbours) // 2, 1) / (shape[0] * shape[1])
    return max(min_window(tile_size), round(np.sqrt(WINDOW_PAIRS / density)))


@dataclass(frozen=True)
class Placement:
    """Kept tiles (centre x, centre y, label) and their 2010 energy."""

    xs: np.ndarray
    ys: np.ndarray
    labels: np.ndarray
    # ``mosaic_energy`` of the kept tiles.
    energy: float
    # Proven lower bound on the energy of any overlap-free candidate
    # set (column generation only).
    lower_bound: float | None = None


@dataclass(frozen=True)
class _Problem:
    xs: np.ndarray
    ys: np.ndarray
    labels: np.ndarray
    # D_p(label) - gap_weight, always negative.
    cost: np.ndarray
    # Symmetric CSR of interacting candidate pairs: overlap (forbidden)
    # or the smoothness weight V_pq > 0.
    indptr: np.ndarray
    neighbours: np.ndarray
    overlap: np.ndarray
    weight: np.ndarray
    # Random 64-bit key per candidate, to hash pixel cliques.
    keys: np.ndarray
    offsets_y: np.ndarray
    offsets_x: np.ndarray
    areas: np.ndarray
    reach: int


def _build_problem(
    field: np.ndarray,
    data_costs: np.ndarray,
    tile_size: int,
    orientations: int,
    smoothness_weight: float,
    gap_weight: float,
    min_visibility: float,
    orientation_slack: int,
) -> _Problem:
    table = get_tile_overlap_table(tile_size, orientations)
    base = field.astype(np.int64)
    shifts = sorted(
        {d % orientations for d in range(-orientation_slack, orientation_slack + 1)}
    )
    parts = []
    for shift in shifts:
        labels = (base + shift) % orientations
        cost = (
            np.take_along_axis(data_costs, labels[..., None], axis=2)[..., 0]
            .astype(np.float64)
            - gap_weight
        )
        keep = (cost < 0.0) & eligible_centres(
            labels, tile_size, orientations, min_visibility
        )
        ys, xs = np.nonzero(keep)
        parts.append((xs, ys, labels[keep], cost[keep]))
    xs, ys, labels, cost = (
        np.concatenate([part[k] for part in parts]) for k in range(4)
    )
    xs = xs.astype(np.int64)
    ys = ys.astype(np.int64)

    i, j = close_pairs(xs, ys, None, None, tile_size)
    overlap = table.overlap_areas(
        xs[j] - xs[i], ys[j] - ys[i], labels[i], labels[j]
    ) > 0
    weight = np.where(
        overlap,
        0.0,
        smoothness_weight * angle_distance_matrix(orientations)[labels[i], labels[j]],
    )
    used = overlap | (weight > 0.0)
    i, j, overlap, weight = i[used], j[used], overlap[used], weight[used]
    source = np.concatenate([i, j])
    order = np.argsort(source, kind="stable")
    indptr = np.zeros(len(xs) + 1, dtype=np.int64)
    np.cumsum(np.bincount(source, minlength=len(xs)), out=indptr[1:])
    keys = np.random.default_rng(0).integers(
        np.iinfo(np.int64).min, np.iinfo(np.int64).max,
        size=len(xs), dtype=np.int64,
    )
    return _Problem(
        xs, ys, labels, cost, indptr,
        np.concatenate([j, i])[order],
        np.concatenate([overlap, overlap])[order],
        np.concatenate([weight, weight])[order].astype(np.float64),
        keys, table.offsets_y, table.offsets_x, table.areas, table.reach,
    )


@jit(nogil=True)
def _window_model(
    free, x0, y0, x1, y1, selected, cost, indptr, neighbours, overlap,
    weight, xs, ys, labels, keys, offsets_y, offsets_x, areas, reach,
):
    """MILP data of one window, everything outside it fixed.

    ``free`` (ascending) are the candidates centred in the window. A
    candidate overlapping a fixed kept tile is excluded; the smoothness
    with fixed kept tiles moves into its linear cost. Returns the kept
    mask over ``free``, the linear costs and pair terms (local indices)
    of the remaining candidates, and their distinct pixel cliques as
    CSR. Tiles are taken unclipped, as in the overlap table.
    """
    count = free.shape[0]
    allowed = np.ones(count, dtype=np.bool_)
    linear_all = np.empty(count)
    for a in range(count):
        v = free[a]
        linear_all[a] = cost[v]
        for e in range(indptr[v], indptr[v + 1]):
            u = neighbours[e]
            if not selected[u]:
                continue
            if x0 <= xs[u] < x1 and y0 <= ys[u] < y1:
                continue
            if overlap[e]:
                allowed[a] = False
                break
            linear_all[a] += weight[e]
    local = np.full(count, -1, dtype=np.int64)
    m = 0
    for a in range(count):
        if allowed[a]:
            local[a] = m
            m += 1
    linear = np.empty(m)
    for a in range(count):
        if allowed[a]:
            linear[local[a]] = linear_all[a]

    pairs = 0
    for a in range(count):
        if not allowed[a]:
            continue
        v = free[a]
        for e in range(indptr[v], indptr[v + 1]):
            u = neighbours[e]
            if u > v and not overlap[e] and x0 <= xs[u] < x1 and y0 <= ys[u] < y1:
                if allowed[np.searchsorted(free, u)]:
                    pairs += 1
    pair_a = np.empty(pairs, dtype=np.int64)
    pair_b = np.empty(pairs, dtype=np.int64)
    pair_w = np.empty(pairs)
    p = 0
    for a in range(count):
        if not allowed[a]:
            continue
        v = free[a]
        for e in range(indptr[v], indptr[v + 1]):
            u = neighbours[e]
            if u > v and not overlap[e] and x0 <= xs[u] < x1 and y0 <= ys[u] < y1:
                b = np.searchsorted(free, u)
                if allowed[b]:
                    pair_a[p] = local[a]
                    pair_b[p] = local[b]
                    pair_w[p] = weight[e]
                    p += 1

    # Candidates per pixel of the window grown by the tile reach.
    grid_w = x1 - x0 + 2 * reach
    grid_h = y1 - y0 + 2 * reach
    start = np.zeros(grid_w * grid_h + 1, dtype=np.int64)
    for a in range(count):
        if not allowed[a]:
            continue
        v = free[a]
        label = labels[v]
        for q in range(areas[label]):
            pixel = (ys[v] + offsets_y[label, q] - y0 + reach) * grid_w + (
                xs[v] + offsets_x[label, q] - x0 + reach
            )
            start[pixel + 1] += 1
    for pixel in range(grid_w * grid_h):
        start[pixel + 1] += start[pixel]
    members = np.empty(start[-1], dtype=np.int64)
    hashes = np.zeros(grid_w * grid_h, dtype=np.int64)
    fill = start[:-1].copy()
    for a in range(count):
        if not allowed[a]:
            continue
        v = free[a]
        label = labels[v]
        for q in range(areas[label]):
            pixel = (ys[v] + offsets_y[label, q] - y0 + reach) * grid_w + (
                xs[v] + offsets_x[label, q] - x0 + reach
            )
            members[fill[pixel]] = local[a]
            fill[pixel] += 1
            hashes[pixel] += keys[v]

    # Pixels shared by two or more tiles whose member set no 4-neighbour
    # pixel contains strictly (ties go to the lower pixel): a dropped set
    # is always inside a kept one, so its constraint is implied.
    pixels = grid_w * grid_h
    maximal = np.zeros(pixels, dtype=np.bool_)
    shared = 0
    for pixel in range(pixels):
        size = start[pixel + 1] - start[pixel]
        if size < 2:
            continue
        py, px = pixel // grid_w, pixel % grid_w
        dominated = False
        for step in range(4):
            qy = py + (1 if step == 0 else -1 if step == 1 else 0)
            qx = px + (1 if step == 2 else -1 if step == 3 else 0)
            if qy < 0 or qy >= grid_h or qx < 0 or qx >= grid_w:
                continue
            other = qy * grid_w + qx
            other_size = start[other + 1] - start[other]
            if other_size < size or (other_size == size and other > pixel):
                continue
            # Both lists ascend: merge to test inclusion.
            i = start[pixel]
            j = start[other]
            while i < start[pixel + 1] and j < start[other + 1]:
                if members[i] == members[j]:
                    i += 1
                    j += 1
                elif members[i] > members[j]:
                    j += 1
                else:
                    break
            if i == start[pixel + 1]:
                dominated = True
                break
        if not dominated:
            maximal[pixel] = True
            shared += 1
    candidates = np.empty(shared, dtype=np.int64)
    k = 0
    for pixel in range(pixels):
        if maximal[pixel]:
            candidates[k] = pixel
            k += 1
    order = np.argsort(hashes[candidates])
    keep = np.zeros(shared, dtype=np.bool_)
    first = 0
    while first < shared:
        last = first
        group_hash = hashes[candidates[order[first]]]
        while last < shared and hashes[candidates[order[last]]] == group_hash:
            last += 1
        for a in range(first, last):
            pa = candidates[order[a]]
            duplicate = False
            for b in range(first, a):
                if not keep[b]:
                    continue
                pb = candidates[order[b]]
                size = start[pa + 1] - start[pa]
                if start[pb + 1] - start[pb] != size:
                    continue
                same = True
                for r in range(size):
                    if members[start[pa] + r] != members[start[pb] + r]:
                        same = False
                        break
                if same:
                    duplicate = True
                    break
            keep[a] = not duplicate
        first = last

    rows = 0
    nonzeros = 0
    for a in range(shared):
        if keep[a]:
            pixel = candidates[order[a]]
            rows += 1
            nonzeros += start[pixel + 1] - start[pixel]
    row_ptr = np.zeros(rows + 1, dtype=np.int64)
    columns = np.empty(nonzeros, dtype=np.int64)
    r = 0
    for a in range(shared):
        if keep[a]:
            pixel = candidates[order[a]]
            size = start[pixel + 1] - start[pixel]
            columns[row_ptr[r]:row_ptr[r] + size] = members[
                start[pixel]:start[pixel + 1]
            ]
            row_ptr[r + 1] = row_ptr[r] + size
            r += 1
    return allowed, linear, pair_a, pair_b, pair_w, row_ptr, columns


def _model(
    problem: _Problem,
    free: np.ndarray,
    box: tuple[int, int, int, int],
    selected: np.ndarray,
):
    """``_window_model`` of ``free`` (ascending) in ``box``."""
    return _window_model(
        free, *box, selected, problem.cost, problem.indptr,
        problem.neighbours, problem.overlap, problem.weight, problem.xs,
        problem.ys, problem.labels, problem.keys, problem.offsets_y,
        problem.offsets_x, problem.areas, problem.reach,
    )


def _solve_model(
    linear: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    pair_w: np.ndarray,
    row_ptr: np.ndarray,
    columns: np.ndarray,
    time_limit: float,
) -> tuple[np.ndarray | None, float]:
    """Minimise ``linear @ x + pair_w @ (x[pair_a] * x[pair_b])``, x binary.

    At most one candidate per pixel clique (CSR ``row_ptr``/``columns``).
    Returns the best kept mask found (None if the solver found none in
    ``time_limit`` seconds) and a lower bound on the optimum.
    """
    m = len(linear)
    pairs = len(pair_w)
    cliques = len(row_ptr) - 1
    # Without constraints, or when no candidate pays (pair weights are
    # positive), the best set keeps exactly the negative candidates.
    if m == 0 or cliques + pairs == 0 or linear.min() >= 0.0:
        kept = linear < 0.0
        return kept, float(linear[kept].sum())
    # Smoothness product y_ab >= x_a + x_b - 1; minimising w_ab > 0
    # makes y_ab = x_a * x_b, so y stays continuous.
    indptr = np.concatenate([row_ptr, row_ptr[-1] + 3 * np.arange(1, pairs + 1)])
    indices = np.concatenate([
        columns,
        np.stack([pair_a, pair_b, m + np.arange(pairs)], axis=1).ravel(),
    ])
    data = np.concatenate([np.ones(len(columns)), np.tile([1.0, 1.0, -1.0], pairs)])
    matrix = csr_matrix((data, indices, indptr), shape=(cliques + pairs, m + pairs))
    result = milp(
        np.concatenate([linear, pair_w]),
        integrality=np.concatenate([np.ones(m), np.zeros(pairs)]),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(matrix, -np.inf, 1.0),
        options={"time_limit": time_limit},
    )
    # Keeping every paying candidate, ignoring cliques and pairs, is a
    # relaxation: a bound even when the solver reports none.
    bound = float(linear[linear < 0.0].sum())
    dual = getattr(result, "mip_dual_bound", None)
    if dual is not None and np.isfinite(dual):
        bound = max(bound, float(dual))
    if result.x is None:
        return None, bound
    return result.x[:m] > 0.5, bound


def _energy(problem: _Problem, selected: np.ndarray) -> float:
    """``mosaic_energy`` of the kept mask (``inf`` on overlap)."""
    source = np.repeat(np.arange(len(selected)), np.diff(problem.indptr))
    both = selected[source] & selected[problem.neighbours]
    if np.any(both & problem.overlap):
        return float("inf")
    # Each pair appears twice in the symmetric CSR.
    return float(problem.cost[selected].sum() + problem.weight[both].sum() / 2.0)


@jit()
def _greedy(cost, indptr, neighbours, overlap, weight):
    """Kept mask of a greedy fill, cheapest candidates first, and its energy.

    A candidate is kept when it overlaps no kept tile and lowers the
    energy given the tiles kept so far.
    """
    count = cost.shape[0]
    selected = np.zeros(count, dtype=np.bool_)
    blocked = np.zeros(count, dtype=np.bool_)
    energy = 0.0
    for v in np.argsort(cost):
        if blocked[v]:
            continue
        delta = cost[v]
        for e in range(indptr[v], indptr[v + 1]):
            if selected[neighbours[e]]:
                delta += weight[e]
        if delta >= 0.0:
            continue
        selected[v] = True
        energy += delta
        for e in range(indptr[v], indptr[v + 1]):
            if overlap[e]:
                blocked[neighbours[e]] = True
    return selected, energy


def _solve_window(
    problem: _Problem,
    box: tuple[int, int, int, int],
    free: np.ndarray,
    selected: np.ndarray,
    time_limit: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Best kept set of ``free`` given the rest; (vars, values, energy change)."""
    allowed, linear, pair_a, pair_b, pair_w, row_ptr, columns = _model(
        problem, free, box, selected
    )
    variables = free[allowed]
    old = selected[variables]
    if len(variables) == 0:
        return variables, old, 0.0
    new, _ = _solve_model(
        linear, pair_a, pair_b, pair_w, row_ptr, columns, time_limit
    )
    if new is None:
        return variables, old, 0.0

    def value(kept: np.ndarray) -> float:
        return float(linear @ kept + pair_w @ (kept[pair_a] & kept[pair_b]))

    # The current state is feasible here, so a solve stopped by the time
    # limit with something worse is discarded.
    delta = value(new) - value(old)
    if delta >= 0.0:
        return variables, old, 0.0
    return variables, new, delta


def place_tiles(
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
    callback: PlacementCallback | None = None,
) -> Placement:
    """Kept tiles (centre x, centre y, label) minimising the 2010 energy.

    ``window`` is the window side in pixels (default: about
    ``WINDOW_PAIRS`` interacting pairs per window, at least
    ``min_window(tile_size)``); ``time_limit`` bounds each
    window solve in seconds. Sweeps stop once one gains less than
    ``SWEEP_TOLERANCE * |energy|``, or after ``max_sweeps``. With
    ``orientation_slack > 0`` the search first runs on the fixed field,
    then continues from that result over the joint candidates (a
    superset), so it never ends above the fixed-field result; each
    phase has its own ``max_sweeps`` and the sweep index keeps counting
    across phases. The energy
    reported to ``callback`` and returned is ``mosaic_energy`` of the
    kept tiles.
    """
    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        return _lns(
            pool, field, data_costs, tile_size, orientations,
            smoothness_weight, gap_weight, min_visibility,
            orientation_slack, window, time_limit, max_sweeps, callback,
        ).placement()


@dataclass
class _Search:
    """State of a window search: kept mask over ``problem``'s candidates."""

    problem: _Problem
    selected: np.ndarray
    energy: float
    # Window side, next sweep index.
    size: int
    sweep: int

    def placement(self, lower_bound: float | None = None) -> Placement:
        keep = self.selected
        return Placement(
            self.problem.xs[keep], self.problem.ys[keep],
            self.problem.labels[keep], self.energy, lower_bound,
        )


def _lns(
    pool: ThreadPoolExecutor,
    field: np.ndarray,
    data_costs: np.ndarray,
    tile_size: int,
    orientations: int,
    smoothness_weight: float,
    gap_weight: float,
    min_visibility: float,
    orientation_slack: int,
    window: int | None,
    time_limit: float,
    max_sweeps: int | None,
    callback: PlacementCallback | None,
) -> _Search:
    """Greedy start, then window sweeps (see ``place_tiles``)."""
    if orientation_slack < 0:
        raise ValueError("orientation_slack must be non-negative")
    if window is not None and window < min_window(tile_size):
        raise ValueError(
            f"window must be at least sqrt(2) * tile_size = {min_window(tile_size)}"
        )
    problem = _build_problem(
        field, data_costs, tile_size, orientations, smoothness_weight,
        gap_weight, min_visibility, orientation_slack,
    )
    size = window if window is not None else default_window(problem, field.shape, tile_size)
    sweep = 0
    if orientation_slack == 0:
        selected, energy = _greedy(
            problem.cost, problem.indptr, problem.neighbours,
            problem.overlap, problem.weight,
        )
    else:
        fixed = _build_problem(
            field, data_costs, tile_size, orientations, smoothness_weight,
            gap_weight, min_visibility, 0,
        )
        kept, energy = _greedy(
            fixed.cost, fixed.indptr, fixed.neighbours, fixed.overlap,
            fixed.weight,
        )
        kept, energy, sweep = _search(
            pool, fixed, kept, energy, size, 0, time_limit, max_sweeps,
            callback,
        )
        # Fixed candidates are joint candidates: carry the kept set over.
        def code(p: _Problem, keep: np.ndarray | slice) -> np.ndarray:
            return (
                p.ys[keep].astype(np.int64) * field.shape[1] + p.xs[keep]
            ) * orientations + p.labels[keep]

        codes = code(problem, slice(None))
        order = np.argsort(codes)
        selected = np.zeros(len(problem.xs), dtype=bool)
        selected[order[np.searchsorted(codes[order], code(fixed, kept))]] = True
    selected, energy, sweep = _search(
        pool, problem, selected, energy, size, sweep, time_limit,
        max_sweeps, callback,
    )
    return _Search(problem, selected, float(energy), size, sweep)


def _search(
    pool: ThreadPoolExecutor,
    problem: _Problem,
    selected: np.ndarray,
    energy: float,
    size: int,
    sweep: int,
    time_limit: float,
    max_sweeps: int | None,
    callback: PlacementCallback | None,
) -> tuple[np.ndarray, float, int]:
    """Window sweeps from ``selected``; returns kept mask, energy, next sweep."""
    first = sweep
    while len(selected) and (max_sweeps is None or sweep - first < max_sweeps):
        offset = (size // 2) * (sweep % 2)
        column = (problem.xs + offset) // size
        row = (problem.ys + offset) // size
        key = row * (column.max() + 1) + column
        order = np.argsort(key, kind="stable")
        bounds = np.flatnonzero(np.diff(key[order])) + 1
        groups = np.split(order, bounds)
        batches: list[list[tuple[tuple[int, int, int, int], np.ndarray]]] = [
            [] for _ in range(4)
        ]
        for free in groups:
            gx, gy = int(column[free[0]]), int(row[free[0]])
            x0, y0 = gx * size - offset, gy * size - offset
            batches[gx % 2 + 2 * (gy % 2)].append(
                ((x0, y0, x0 + size, y0 + size), np.sort(free))
            )
        before = energy
        done = 0
        if callback is not None:
            callback(sweep, 0, len(groups), energy)
        for batch in batches:
            futures = [
                pool.submit(_solve_window, problem, box, free, selected, time_limit)
                for box, free in batch
            ]
            for future in as_completed(futures):
                variables, values, delta = future.result()
                selected[variables] = values
                energy += delta
                done += 1
                if callback is not None:
                    callback(sweep, done, len(groups), energy)
        sweep += 1
        if before - energy <= SWEEP_TOLERANCE * abs(energy):
            break
    return selected, energy, sweep
