"""Verify the GOSPA distance and its powered cost decomposition."""

from itertools import permutations
from math import dist, sqrt

import numpy as np
import pytest

from rfs_filters.util.gospa import GOSPA, calculate_gospa


def test_empty_sets():
    points = [[0, 0], [1, 1]]
    assert calculate_gospa([], []) == GOSPA(0, {}, 0, 0, 0)
    assert calculate_gospa(points, np.empty((0, 2))) == GOSPA(10, {}, 0, 100, 0)
    assert calculate_gospa(np.empty((0, 4)), points) == GOSPA(10, {}, 0, 0, 100)


def test_cutoff_applies_before_raising_to_the_power():
    # A five-metre separation costs 25 even though that exceeds c = 10.
    assert calculate_gospa([0, 0], [3, 4]) == GOSPA(5, {0: 0}, 25, 0, 0)


@pytest.mark.parametrize("separation", [10, 20])
def test_at_or_above_cutoff_is_a_miss_and_a_false_track(separation):
    assert calculate_gospa([0, 0], [separation, 0]) == GOSPA(10, {}, 0, 50, 50)


def test_smaller_alpha_keeps_saturated_pairs():
    result = calculate_gospa([[0, 0], [20, 0]], [[0, 0], [40, 0], [50, 0]], c=3, p=3, alpha=0.5)
    assert len(result.assignment) == 2
    assert result.assignment[0] == 0
    assert (result.localization, result.missed, result.false) == (27, 0, 54)
    assert result.distance == pytest.approx(81 ** (1 / 3))


def test_reordered_tracks_with_extra_estimate_and_legacy_column_vectors():
    targets = np.array([[0, 0, 1, -1], [20, 0, 5, 6]])[..., None]
    tracks = [(20, 4), (1, 0), (100, 100)]
    assert calculate_gospa(targets, tracks) == GOSPA(sqrt(67), {0: 1, 1: 0}, 17, 0, 50)
    assert calculate_gospa(tracks, targets) == GOSPA(sqrt(67), {0: 1, 1: 0}, 17, 50, 0)


def test_velocity_is_ignored_and_a_single_column_is_one_state():
    state = np.array([[2], [4], [-3], [8]])
    assert calculate_gospa(state, [2, 4, 80, 90]) == GOSPA(0, {0: 0}, 0, 0, 0)
    assert calculate_gospa(state[:2], [(2, 4)]).distance == 0


@pytest.mark.parametrize(("c", "p", "alpha"), [(10, 2, 2), (0.5, 1, 1), (4, 1.5, 1.2)])
def test_against_definition_by_exhaustive_assignment(c, p, alpha):
    targets = [[0, 0], [1, 3], [5, 0]]
    tracks = [[0, 2], [0.2, 0], [60, 10], [50, 5]]
    best_cost = min(
        sum(min(dist(x, y), c) ** p for x, y in zip(targets, order, strict=True))
        for order in permutations(tracks, len(targets))
    )
    expected = best_cost + (len(tracks) - len(targets)) * c**p / alpha
    result = calculate_gospa(targets, tracks, c, p, alpha)
    assert result.distance**p == pytest.approx(expected)
    assert result.localization + result.missed + result.false == pytest.approx(expected)
    reverse = calculate_gospa(tracks, targets, c, p, alpha)
    assert reverse.distance == pytest.approx(result.distance)
    assert (reverse.missed, reverse.false) == (result.false, result.missed)


@pytest.mark.parametrize(
    "invalid",
    [
        {"c": 0},
        {"c": np.inf},
        {"p": 0.9},
        {"p": np.nan},
        {"alpha": 0},
        {"alpha": 2.1},
        {"alpha": np.nan},
    ],
)
def test_invalid_parameters_even_for_empty_sets(invalid):
    with pytest.raises(ValueError):
        calculate_gospa([], [], **invalid)


@pytest.mark.parametrize("states", [[2], [1, 2, 3], [[np.nan, 0]], [[0, np.inf]]])
def test_invalid_states(states):
    with pytest.raises(ValueError):
        calculate_gospa(states, [])
