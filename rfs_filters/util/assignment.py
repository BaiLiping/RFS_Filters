"""Rank one-to-one associations with Murty's partitioning algorithm."""

from collections.abc import Iterator
from heapq import heappop, heappush
from operator import index

import numpy as np
from scipy.optimize import linear_sum_assignment


def ranked_assignments(costs: np.ndarray, k: int) -> Iterator[tuple[float, tuple[int, ...]]]:
    """Yield up to k distinct (total cost, column per row) pairs, cheapest first.

    Every row must use a different column. Extra columns may stay unused, and
    positive infinity forbids an edge. In PMBM and JPDA each row represents
    an old track with one private column for a missed detection.

    An infeasible matrix has no solutions. With zero rows the only assignment
    is empty. A nonpositive k requests no solutions.
    """
    k = index(k)
    costs = np.asarray(costs, dtype=float)
    if costs.ndim != 2 or np.isnan(costs).any() or np.isneginf(costs).any():
        raise ValueError("Expected a cost matrix with finite entries or positive infinity")

    n_rows, n_columns = costs.shape
    if k <= 0 or n_rows > n_columns:
        return
    if n_rows == 0:
        yield 0.0, ()
        return

    rows = np.arange(n_rows)
    pending = []

    def queue_best(
        remaining: np.ndarray, prefix: tuple[int, ...], excluded: tuple[int, ...]
    ) -> None:
        """Queue the best completion of a fixed prefix, if there is one."""
        try:
            _, selected = linear_sum_assignment(remaining)
        except ValueError:
            # Even if every row has a choice, several may need the same column.
            return
        columns = prefix + tuple(selected.tolist())
        total = float(costs[rows, columns].sum())
        # Keep only the constraints needed to reconstruct this partition.
        heappush(pending, (total, columns, len(prefix), excluded))

    queue_best(costs, (), ())
    while pending:
        total, columns, first, excluded = heappop(pending)
        yield total, columns
        k -= 1
        if k == 0:
            return

        # Each alternative has a unique first row where it differs from this
        # solution. Branch there, fixing all preceding choices and forbidding
        # the chosen edge. This partitions the alternatives without duplicates.
        remaining = costs[first:].copy()
        remaining[:, columns[:first]] = np.inf
        remaining[0, excluded] = np.inf
        for row in range(first, n_rows):
            column = columns[row]
            remaining[0, column] = np.inf
            if np.isfinite(remaining[0]).any():
                queue_best(remaining, columns[:row], excluded + (column,))

            # Later branches agree on this row, so its column is now taken.
            # The exclusions applied only to the row we just fixed.
            remaining = remaining[1:]
            remaining[:, column] = np.inf
            excluded = ()


def assignment_costs(odds: np.ndarray) -> np.ndarray:
    """Add one private miss column per track, with the miss as unit baseline.

    odds[i, j] compares assigning measurement j to track i with leaving both
    unassigned. Zeros become forbidden edges. Separate miss columns allow any
    number of tracks to be missed without introducing duplicate permutations.
    """
    rows, columns = odds.shape
    costs = np.full((rows, columns + rows), np.inf)
    with np.errstate(divide="ignore"):
        costs[:, :columns] = -np.log(odds)
    np.fill_diagonal(costs[:, columns:], 0.0)
    return costs
