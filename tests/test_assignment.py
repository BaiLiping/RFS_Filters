"""Check ranked associations against exhaustive search on small matrices."""

from itertools import permutations
from unittest.mock import Mock

import numpy as np
import pytest

from rfs_filters.util import assignment
from rfs_filters.util.assignment import ranked_assignments


def exhaustive(costs):
    """Enumerate all finite assignments without introducing dummy rows."""
    rows, columns = costs.shape
    result = {}
    for selected in permutations(range(columns), rows):
        total = sum(costs[row, column] for row, column in enumerate(selected))
        if np.isfinite(total):
            result[selected] = total
    return result


@pytest.mark.parametrize("shape", [(1, 4), (3, 3), (2, 5), (4, 6)])
def test_ranked_assignments_match_exhaustive_search(shape):
    rng = np.random.default_rng(42)
    for _ in range(5):
        costs = rng.normal(size=shape)
        costs[rng.random(shape) < 0.3] = np.inf
        costs.flags.writeable = False
        expected = exhaustive(costs)
        for k in (1, 3, len(expected) + 1):
            actual = list(ranked_assignments(costs, k))
            best_costs = sorted(expected.values())[:k]
            assert [total for total, _ in actual] == pytest.approx(best_costs)
            assert len({selected for _, selected in actual}) == len(actual)
            for total, selected in actual:
                assert total == pytest.approx(expected[selected])


def test_tied_rectangular_assignments_each_appear_once():
    costs = np.zeros((3, 4))
    actual = list(ranked_assignments(costs, 100))
    assert len(actual) == 24
    assert {columns for _, columns in actual} == set(permutations(range(4), 3))
    assert all(total == 0.0 for total, _ in actual)


def test_two_measurements_compete_for_one_track():
    # Column 0 is an old track. Each measurement has its own new-track option.
    costs = np.array([[-3, 1, np.inf], [-2, np.inf, 2]])
    result = list(ranked_assignments(costs, 10))
    assert [total for total, _ in result] == [-1, -1, 3]
    assert {cols for _, cols in result} == {(0, 2), (1, 0), (1, 2)}


@pytest.mark.parametrize(
    "costs",
    [
        np.empty((1, 0)),
        np.zeros((3, 2)),
        np.array([[0, np.inf], [1, np.inf]]),
        np.array([[np.inf, np.inf]]),
    ],
)
def test_infeasible_matrix(costs):
    assert list(ranked_assignments(costs, 10)) == []


@pytest.mark.parametrize("columns", [0, 3])
def test_one_empty_assignment_for_zero_rows(columns):
    assert list(ranked_assignments(np.empty((0, columns)), 10)) == [(0.0, ())]


@pytest.mark.parametrize("k", [0, -1])
def test_nonpositive_limit(k):
    assert list(ranked_assignments(np.zeros((2, 3)), k)) == []


def test_fractional_limit_cannot_exhaust_the_entire_search():
    with pytest.raises(TypeError):
        list(ranked_assignments(np.zeros((2, 3)), 1.5))


@pytest.mark.parametrize("costs", [np.ones(3), np.array([[np.nan]]), np.array([[-np.inf]])])
def test_invalid_costs_are_reported(costs):
    with pytest.raises(ValueError, match="cost matrix"):
        list(ranked_assignments(costs, 2))


def test_skip_forced_branches_and_stop_at_requested_rank(monkeypatch):
    solve = Mock(wraps=assignment.linear_sum_assignment)
    monkeypatch.setattr(assignment, "linear_sum_assignment", solve)
    costs = np.array([[0, 3, 1], [1, 0, 3]])
    assert list(ranked_assignments(costs, 1)) == [(0.0, (0, 1))]
    assert solve.call_count == 1

    solve.reset_mock()
    forced = np.array([[1, np.inf], [np.inf, 2]])
    assert list(ranked_assignments(forced, 10)) == [(3.0, (0, 1))]
    assert solve.call_count == 1
