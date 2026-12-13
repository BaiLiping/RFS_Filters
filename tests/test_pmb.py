"""Numerical checks for track-oriented PMB reduction and sum-product association."""

import numpy as np
import pytest

from rfs_filters import BirthModel, Detection, Model, PMBParameters, make_filter
from rfs_filters.filters.pmb import PMB
from rfs_filters.util.bernoulli import Bernoulli
from rfs_filters.util.gaussian import Gaussian
from rfs_filters.util.mixture import Component


def test_tomb_matches_original_one_measurement_update():
    # Results from the one-track simulation PMB update at revision 51c2ba9.
    tracker = PMB(Model(clutter_density=0.02))
    prior = Gaussian(np.zeros(4), np.eye(4))
    tracker.poisson = [Component(0.75, prior)]
    tracker.tracks = [Bernoulli(10, 0.8, prior)]
    tracker.update([Detection(1, -1)])

    old, new = tracker.tracks
    assert tracker.poisson[0].weight == pytest.approx(0.075)
    assert old.track_id == 10
    assert old.existence == pytest.approx(0.7874450514898731)
    assert new.existence == pytest.approx(0.1843860564225283)
    np.testing.assert_allclose(old.state.mean, [0.446014024, -0.446014024, 0, 0])
    np.testing.assert_allclose(new.state.mean, [0.5, -0.5, 0, 0])
    # Disagreement between the missed and detected states induces correlation.
    assert old.state.covariance[0, 1] == pytest.approx(-0.0240785024207049)


def test_sum_product_normalizes_both_sides_of_the_association_graph():
    tracker = make_filter("spa")
    assert isinstance(tracker, PMB)
    hits = np.array([[2, 3], [4, 5]])
    existing, unused = tracker.belief_propagation(np.ones(2), hits, np.array([0.5, 0.5]))

    # Each track either missed or detected. Each detection has at most one owner.
    np.testing.assert_allclose(existing.sum(axis=1), 1.0)
    np.testing.assert_allclose(existing[:, 1:].sum(axis=0) + unused, 1.0)
    np.testing.assert_allclose(unused, [0.21930464, 0.16770355])


def test_two_poisson_sources_explain_one_measurement_and_gate_out_another():
    tracker = PMB(params=PMBParameters(poisson_gate=1.0))
    tracker.poisson = [
        Component(0.5, Gaussian(np.array([x, 0, 0, 0]), np.eye(4))) for x in (-1, 1)
    ]
    tracker.update([Detection(0, 0), Detection(4, 0)])
    (new,) = tracker.tracks
    # Conditional x means are ±0.5. Add their spread to the within-source variance.
    np.testing.assert_allclose(new.state.mean, np.zeros(4), atol=1e-14)
    np.testing.assert_allclose(new.state.covariance, np.diag([0.75, 0.5, 1.0, 1.0]))


def test_score_based_detection_uses_previous_confidence_for_a_miss():
    tracker = PMB(params=PMBParameters(use_score_as_pd=True))
    prior = Gaussian(np.zeros(4), np.eye(4), Detection(0, 0, score=0.6))
    tracker.poisson = [Component(0.75, prior)]
    tracker.tracks = [Bernoulli(10, 0.8, prior)]
    # A zero-score measurement supplies no evidence for a hit or a new track.
    tracker.update([Detection(0, 0, score=0)])
    (old,) = tracker.tracks
    assert old.existence == pytest.approx((0.8 * 0.4) / (1 - 0.8 * 0.6))
    assert tracker.poisson[0].weight == pytest.approx(0.75 * 0.4)


@pytest.mark.parametrize("name", ["pmb", "pmbm", "gnn-pmb"])
def test_empty_scans_preserve_motion_identity_and_miss_probability(name):
    model = Model(birth=BirthModel(centers=(), position_std=1.0, rate=0.5))
    params = PMBParameters(confidence_threshold=0.8)
    tracker = make_filter(name, model=model, params=params)
    assert tracker.step([]) == []

    observation = Detection(0, 0, vx=2, vy=-3, score=0.9)
    (first,) = tracker.step([observation])
    assert first.weight == 1
    (coasting,) = tracker.step([], dt=0.5)
    assert coasting.track_id == first.track_id
    assert coasting.detection == observation
    # An empty scan permits absence as well as a missed surviving track.
    assert coasting.weight == pytest.approx(0.99 * 0.1 / (1 - 0.99 * 0.9))
    np.testing.assert_allclose(coasting.mean, [1, -1.5, 2, -3])


def test_bounded_belief_propagation_reports_convergence_and_feasible_marginals():
    # Symmetric tracks with almost-certain hits need many iterations.
    args = np.full(2, 0.01), np.full((2, 2), 0.1), np.full(2, 1e-4)
    for tracker, expected in [(PMB(max_iterations=1), False), (PMB(), True)]:
        existing, unused = tracker.belief_propagation(*args)
        assert tracker.converged is expected
        np.testing.assert_allclose(existing.sum(axis=1), 1.0)
        np.testing.assert_allclose(existing[:, 1:].sum(axis=0) + unused, 1.0)
        assert np.all(unused >= 0)
