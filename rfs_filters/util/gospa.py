"""Generalized optimal sub-pattern assignment (Rahmathullah et al., 2017)."""

from math import isfinite
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


class GOSPA(NamedTuple):
    """Target-to-track indices and costs with distance**p = localization + missed + false."""

    distance: float
    assignment: dict[int, int]
    localization: float
    missed: float
    false: float


def _positions(states: ArrayLike, dimensions: int) -> np.ndarray:
    """Read positions or full states, including the original demos' column vectors."""
    data = np.asarray(states, dtype=float)
    if data.shape == (0,):
        return np.empty((0, dimensions))
    if data.ndim >= 2 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim == 1:
        data = data[None, :]
    if data.ndim != 2 or data.shape[1] not in (dimensions, 2 * dimensions):
        raise ValueError(f"Expected {dimensions}D positions or position-velocity states")
    if not np.isfinite(data[:, :dimensions]).all():
        raise ValueError("Positions must be finite")
    return data[:, :dimensions]


def calculate_gospa(
    targets: ArrayLike,
    tracks: ArrayLike,
    c: float = 10.0,
    p: float = 2,
    alpha: float = 2,
    *,
    dimensions: int = 2,
) -> GOSPA:
    """Score one frame using Euclidean distance between target and track positions.

    Each pair costs min(distance, c)**p. Each excess target or track costs
    c**p / alpha. At alpha = 2 a pair at or beyond the cutoff is equivalent
    to one missed target and one false track. For smaller alpha the pair
    stays assigned and contributes its capped cost to localization.
    """
    if not isfinite(c) or c <= 0:
        raise ValueError("The cutoff c must be positive and finite")
    if not isfinite(p) or p < 1:
        raise ValueError("The order p must be finite and at least 1")
    if not 0 < alpha <= 2:
        raise ValueError("alpha must be in (0, 2]")

    if type(dimensions) is not int or dimensions not in (2, 3):
        raise ValueError("dimensions must be 2 or 3")
    distances = cdist(_positions(targets, dimensions), _positions(tracks, dimensions))
    costs = np.minimum(distances, c) ** p
    rows, cols = linear_sum_assignment(costs)
    if alpha == 2:
        matched = distances[rows, cols] < c
        rows, cols = rows[matched], cols[matched]

    assignment = dict(zip(rows.tolist(), cols.tolist(), strict=True))
    localization = float(costs[rows, cols].sum())
    target_count, track_count = costs.shape
    penalty = c**p / alpha
    missed = penalty * (target_count - len(assignment))
    false = penalty * (track_count - len(assignment))
    distance = (localization + missed + false) ** (1 / p)
    return GOSPA(distance, assignment, localization, missed, false)
