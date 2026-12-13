"""Validate joint associations and reduction of the Poisson multi-Bernoulli mixture."""

from itertools import product
from math import exp, log, pi

import numpy as np
import pytest

from rfs_filters import Detection, Model, PMBParameters, make_filter
from rfs_filters.filters.pmbm import PMBM, Hypothesis
from rfs_filters.util.bernoulli import Bernoulli
from rfs_filters.util.gaussian import Gaussian
from rfs_filters.util.mixture import Component


def state(x=0.0):
    return Gaussian(np.array([x, 0.0, 0.0, 0.0]), np.eye(4))


@pytest.mark.parametrize("name", ["pmbm", "gnn-pmb", "pmbmgnn"])
def test_original_one_measurement_update_and_single_hypothesis_variant(name):
    # Reference from 51c2ba9 with the two assignments ranked by exhaustive search.
    tracker = make_filter(name, model=Model(clutter_density=0.02))
    tracker.poisson = [Component(0.75, state())]
    tracker.hypotheses = [Hypothesis(1.0, (Bernoulli(10, 0.8, state()),))]
    tracker.update([Detection(1, -1)])

    (estimate,) = tracker.extract_states()
    assert estimate.track_id == 10
    assert estimate.weight == 1
    np.testing.assert_allclose(estimate.mean, [0.5, -0.5, 0, 0])
    if name == "pmbm":
        hit, miss = tracker.hypotheses
        assert hit.weight == pytest.approx(0.7024230720858223)
        assert miss.weight == pytest.approx(0.29757692791417767)
        old, new = miss.tracks
        assert old.existence == pytest.approx(2 / 7)
        assert new.existence == pytest.approx(0.6196248402554446)
    else:
        (winner,) = tracker.hypotheses
        assert winner.weight == 1.0
        assert len(winner.tracks) == 1


def exhaustive_weights(parents, detections, poisson, model):
    """Enumerate old-track choices and multiply the original likelihoods directly."""

    def likelihood(component, z):
        # For this fixture P = I and R = I, so the innovation covariance is 2 I.
        dx, dy = component.state.mean[:2] - (z.x, z.y)
        return exp(-(dx**2 + dy**2) / 4) / (4 * pi)

    pd = model.detection_probability
    weights = {}
    for parent in parents:
        for choices in product([None, *detections], repeat=len(parent.tracks)):
            used = [z for z in choices if z is not None]
            if len(set(used)) < len(used):
                continue
            weight = parent.weight
            for track, z in zip(parent.tracks, choices, strict=True):
                hit = pd * track.existence
                weight *= 1 - hit if z is None else hit * likelihood(track, z)
            for z in detections:
                if z not in used:
                    weight *= model.clutter_density + pd * poisson.weight * likelihood(
                        poisson, z
                    )
            weights[choices] = weight
    return weights


@pytest.mark.parametrize("limit", [3, 10])
def test_global_ranking_across_parents_matches_exhaustive_search(limit):
    model = Model(detection_probability=0.8, clutter_density=0.02)
    tracker = PMBM(model, max_hypotheses=limit, hypothesis_threshold=0.0)
    a = Bernoulli(10, 0.9, state(0))
    b = Bernoulli(20, 0.7, state(2))
    parents = [Hypothesis(0.55, (a, b)), Hypothesis(0.45, (a,))]
    poisson = Component(0.6, state(1))
    detections = [Detection(0.2, -0.25), Detection(1.2, 0.3)]
    weights = exhaustive_weights(parents, detections, poisson, model)
    best = sorted(weights, key=weights.get, reverse=True)[:limit]
    normalizer = sum(weights[key] for key in best)

    tracker.poisson = [poisson]
    tracker.hypotheses = parents
    tracker.update(detections)
    assert sum(h.weight for h in tracker.hypotheses) == pytest.approx(1.0)
    for hypothesis, choices in zip(tracker.hypotheses, best, strict=True):
        assert hypothesis.weight == pytest.approx(weights[choices] / normalizer)
        old = [t for t in hypothesis.tracks if t.track_id in {10, 20}]
        new = [t for t in hypothesis.tracks if t.track_id not in {10, 20}]
        assert tuple(t.state.detection for t in old) == choices
        assert {t.state.detection for t in new} == set(detections).difference(choices)


def test_empty_scan_reweights_competing_histories():
    tracker = PMBM()
    track = Bernoulli(10, 0.8, state())
    tracker.hypotheses = [Hypothesis(0.6, (track,)), Hypothesis(0.4, ())]
    tracker.update([])

    absent, missed = tracker.hypotheses
    assert absent.tracks == ()
    assert absent.weight == pytest.approx(0.4 / (0.4 + 0.6 * 0.28))
    assert missed.tracks[0].existence == pytest.approx(2 / 7)


def test_pruning_combines_equivalent_histories_before_thresholding():
    tracker = PMBM(params=PMBParameters(existence_threshold=0.05), hypothesis_threshold=0.1)
    a = Bernoulli(1, 0.8, state())
    b = Bernoulli(2, 0.6, state(1))
    weak = Bernoulli(3, 0.01, state(2))
    # Removing 'weak' unites two histories. Their sum changes the winner.
    candidates = [(0.4, (b,)), (0.32, (a, weak)), (0.22, (a,)), (0.06, ())]
    ranked = [(log(weight) - 1000, tracks) for weight, tracks in candidates]
    first, second = tracker.prune(ranked)
    assert first.tracks == (a,)
    assert second.tracks == (b,)
    assert first.weight == pytest.approx(0.54 / 0.94)
    assert second.weight == pytest.approx(0.4 / 0.94)
