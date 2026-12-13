"""Numerical checks for the Gaussian-mixture PHD and cardinalized PHD filters."""

from itertools import product
from math import exp, pi, prod

import numpy as np
import pytest

from rfs_filters.filters import GMCPHD, GMPHD
from rfs_filters.model import BirthModel, Detection, Model
from rfs_filters.util.gaussian import Gaussian
from rfs_filters.util.mixture import Component, prune_and_merge


def component(weight, mean=(0, 0, 0, 0), variance=1.0):
    covariance = np.diag([variance, variance, 1.0, 1.0])
    return Component(weight, Gaussian(np.array(mean, dtype=float), covariance))


def test_phd_update_matches_original_ungated_example():
    # Evaluated with GM_PHD_Filter.update at 51c2ba9, p_D=0.9 and clutter=10/90000.
    tracker = GMPHD(Model(gate=np.inf))
    predicted = [component(0.8, (2, 3, 1, 2))]
    missed, detected = tracker.update(predicted, [Detection(3, 3)])
    assert missed.weight == pytest.approx(0.08)
    assert detected.weight == pytest.approx(0.9975161326042494)
    np.testing.assert_allclose(detected.state.mean, [2.5, 3, 1, 2])
    np.testing.assert_allclose(detected.state.covariance, np.diag([0.5, 0.5, 1, 1]))


def test_phd_gate_excludes_pairs_without_shifting_measurement_indices():
    tracker = GMPHD(Model(gate=1.0))
    predicted = [component(0.8), component(0.6, (5, 0, 0, 0))]
    far, near = Detection(10, 0), Detection(1, 0)
    updated = tracker.update(predicted, [far, near])
    assert [c.state.detection for c in updated] == [None, None, near]
    assert [c.weight for c in updated] == pytest.approx([0.08, 0.06, 0.9975161326042494])


def test_phd_components_compete_for_each_measurement():
    # At z=0 the combined target likelihood equals the clutter density.
    # The two components split the resulting mass of 0.5 in proportion to their weights.
    tracker = GMPHD(Model(detection_probability=0.5, clutter_density=0.5 / (4 * pi)))
    updated = tracker.update([component(0.8), component(0.2)], [Detection(0, 0)])
    assert [c.weight for c in updated] == pytest.approx([0.4, 0.1, 0.4, 0.1])


def test_precise_observation_of_diffuse_birth_keeps_positive_variance():
    # Subtracting nearly equal prior and correction matrices can give zero,
    # making the Mahalanobis distance in the subsequent merge undefined.
    tracker = GMPHD(Model(measurement_variance=(1e-12, 1e-12)))
    _, detected = tracker.update([component(1.0, variance=150**2)], [Detection(0, 0)])
    expected = 1 / (1 / 150**2 + 1 / 1e-12)
    np.testing.assert_allclose(detected.state.covariance, np.diag([expected, expected, 1, 1]))


def test_merge_preserves_between_component_spread_before_capping():
    # The .6 and .2 components together outweigh the isolated .75 component.
    # The candidate's covariance puts it exactly on the merge boundary.
    components = [
        component(0.6),
        component(0.2, (2, 2, 0, 0), variance=4),
        component(0.75, (10, 0, 0, 0)),
        component(0.1),
    ]
    (merged,) = prune_and_merge(components, threshold=0.1, merge_gate=2, limit=1)
    assert merged.weight == pytest.approx(0.8)
    np.testing.assert_allclose(merged.state.mean, [0.5, 0.5, 0, 0])
    expected = np.diag([1.75, 1.75, 1, 1])
    expected[:2, :2] += 0.75  # Covariance of the two means, including the xy cross term.
    np.testing.assert_allclose(merged.state.covariance, expected)


def test_cphd_predicts_binomial_survivors_plus_poisson_births():
    model = Model(survival_probability=0.5, birth=BirthModel(rate=1.0))
    tracker = GMCPHD(model, max_targets=2)
    tracker.initial = False
    tracker.cardinality = np.array([0.0, 0.0, 1.0])
    tracker.intensity = [component(2.0)]
    predicted, prior = tracker.predict([], dt=1.0)
    # Convolve [1, 2, 1]/4 with exp(-1) * [1, 1, 1/2], truncate at 2 and normalize.
    np.testing.assert_allclose(prior, np.array([2, 6, 7]) / 15)
    assert sum(c.weight for c in predicted) == pytest.approx(prior @ tracker.counts)


def test_cphd_large_birth_rate_stays_finite_when_truncated():
    tracker = GMCPHD(Model(birth=BirthModel(initial_rate=1000)), max_targets=10)
    predicted, prior = tracker.predict([], dt=1.0)
    # The common exp(-1000) factor underflows. Ratios of successive terms remain finite.
    expected = np.ones(11)
    for n in range(1, len(expected)):
        expected[n] = expected[n - 1] * 1000 / n
    np.testing.assert_allclose(prior, expected / expected.sum())
    assert sum(c.weight for c in predicted) == pytest.approx(prior @ tracker.counts)


def exhaustive_update(prior, ratios, p_detection):
    """Enumerate assignments for labeled targets, using -1 for each miss."""
    counts = np.zeros_like(prior)
    detected = np.zeros_like(ratios)
    missed = 0.0
    for n, probability in enumerate(prior):
        for choices in product(range(-1, len(ratios)), repeat=n):
            assigned = [i for i in choices if i >= 0]
            if len(set(assigned)) != len(assigned):
                continue  # Two targets cannot generate the same measurement.
            weight = probability * prod(
                1 - p_detection if i == -1 else ratios[i] for i in choices
            )
            counts[n] += weight
            missed += choices.count(-1) * weight
            for i in assigned:
                detected[i] += weight
    total = counts.sum()
    return counts / total, detected / total, missed / total


def test_cphd_update_matches_exhaustive_joint_associations():
    tracker = GMCPHD(
        Model(detection_probability=0.7, clutter_density=0.1, gate=4), max_targets=3
    )
    prior = np.array([0.1, 0.4, 0.4, 0.1])
    measurements = [Detection(x, 0) for x in (0, 1, 2, 4)]
    # S = 2I. The final point has squared Mahalanobis distance 8, outside the gate.
    ratios = 0.7 * np.array([1, exp(-0.25), exp(-1), 0]) / (4 * pi * 0.1)
    counts, detected, missed = exhaustive_update(prior, ratios, 0.7)
    updated, posterior = tracker.update([component(1.5)], prior, measurements)
    np.testing.assert_allclose(posterior, counts)
    weights = {c.state.detection: c.weight for c in updated}
    assert weights[None] == pytest.approx(missed)
    np.testing.assert_allclose([weights.get(z, 0) for z in measurements], detected)
    assert sum(c.weight for c in updated) == pytest.approx(posterior @ tracker.counts)


def test_cphd_known_count_is_preserved_when_all_targets_are_missed():
    tracker = GMCPHD(max_targets=2)
    prior = np.array([0.0, 0.0, 1.0])
    updated, posterior = tracker.update([component(2.0)], prior, [])
    np.testing.assert_allclose(posterior, prior)
    assert sum(c.weight for c in updated) == pytest.approx(2.0)


def test_cphd_matches_small_nonzero_expected_count_after_a_long_gap():
    tracker = GMCPHD(Model(birth=BirthModel(rate=0), detection_probability=0.99))
    for _ in range(90):
        tracker.step([])
    expected = tracker.cardinality @ tracker.counts
    assert 0 < expected < 1e-160
    assert sum(c.weight for c in tracker.intensity) / expected == pytest.approx(1)


def test_cphd_dense_scan_preserves_symmetry_without_overflow():
    tracker = GMCPHD(max_targets=4)
    prior = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    # Four detections are overwhelmingly probable, but each of 100 is equally likely.
    posterior, detected, missed = tracker.cardinality_update(prior, np.full(100, 1e100))
    np.testing.assert_allclose(posterior, prior)
    np.testing.assert_allclose(detected, 4 / 100)
    assert missed == pytest.approx(0.0)


@pytest.mark.parametrize("threshold", [0.0, 10.0])
def test_cphd_restores_count_after_capping_or_pruning_all_components(threshold):
    tracker = GMCPHD(max_components=1, prune_threshold=threshold)
    for scan in ([Detection(100, 100), Detection(140, 130)], [], [Detection(102, 101)]):
        tracker.step(scan)
        assert len(tracker.intensity) == 1
        assert tracker.cardinality.sum() == pytest.approx(1.0)
        assert tracker.intensity[0].weight == pytest.approx(
            tracker.cardinality @ tracker.counts
        )
