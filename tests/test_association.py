"""Small association examples that distinguish hard, independent and joint decisions."""

import numpy as np
import pytest

from rfs_filters import Detection, Model
from rfs_filters.filters import GNN, JPDA, PDA
from rfs_filters.util.gaussian import Gaussian, motion, project


def test_one_detection_two_tracks():
    # The joint events are both missed, hit by A, and hit by B, with weights 1, 4, 2.
    odds = np.array([[4.0], [2.0]])
    assert GNN.associate(odds) == {0: 0}
    np.testing.assert_allclose(PDA.associate(odds), [[4 / 5], [2 / 3]])
    np.testing.assert_allclose(JPDA().associate(odds), [[4 / 7], [2 / 7]])


def test_gnn_reserves_private_misses_and_solves_globally():
    # Taking row 0's best edge would block row 1's only viable choice.
    odds = np.array([[5, 4, 0], [3, 0, 0], [0, 0, 0.1], [0, 0, 0]])
    assert GNN.associate(odds) == {0: 1, 1: 0}


def test_jpda_factors_disconnected_groups_before_applying_event_limit():
    odds = np.array([[4, 0, 0], [2, 0, 0], [0, 3, 5], [0, 0, 0]])
    # Each group has three events. Enumerating all groups together would need nine.
    probabilities = JPDA(max_events=3).associate(odds)
    np.testing.assert_allclose(
        probabilities, [[4 / 7, 0, 0], [2 / 7, 0, 0], [0, 3 / 9, 5 / 9], [0, 0, 0]]
    )


@pytest.mark.parametrize("filter_class", [GNN, PDA, JPDA])
def test_confirmation_motion_deletion_and_reset(filter_class):
    tracker = filter_class(confirmation_hits=2, max_misses=2)
    assert tracker.step([]) == []
    assert tracker.step([Detection(0, 0, 2, -1)]) == []
    (confirmed,) = tracker.step([Detection(1, -0.5)], dt=0.5)
    (miss,) = tracker.step([], dt=0.25)
    np.testing.assert_allclose(miss.mean, [1.5, -0.75, 2, -1])
    assert confirmed.track_id == miss.track_id
    assert tracker.step([]) == []
    assert tracker.step([Detection(0, 0)]) == []
    (next_track,) = tracker.step([Detection(0, 0)])
    assert next_track.track_id != confirmed.track_id


@pytest.mark.parametrize("filter_class", [PDA, JPDA])
def test_symmetric_measurements_preserve_mean_and_add_spread(filter_class):
    model = Model(clutter_density=0.01, acceleration_std=0)
    tracker = filter_class(model, confirmation_hits=1)
    tracker.step([Detection(0, 0)])
    tracker.step([Detection(-1, 0), Detection(1, 0)])
    posterior = tracker.bank.tracks[0].state
    np.testing.assert_allclose(posterior.mean, np.zeros(4), atol=1e-14)
    assert posterior.covariance[0, 0] > posterior.covariance[1, 1]


def test_elapsed_time_scales_acceleration_noise():
    transition, noise = motion(Model(acceleration_std=2), dt=0.5)
    np.testing.assert_allclose(transition @ [2, 1, 4, -2], [4, 0, 4, -2])
    np.testing.assert_allclose(noise[np.ix_([0, 2], [0, 2])], [[0.0625, 0.25], [0.25, 1.0]])
    assert noise[0, 1] == 0


def test_correlated_gaussian_likelihood_and_gain():
    state = Gaussian(
        np.array([1, 2, 0, 0]),
        np.array([[2, 1, 1, 0], [1, 3, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]]),
    )
    prediction = project(state, np.array([[2, 3], [40, 40]]), Model())
    # S = [[3,1],[1,4]], so det(S) = 11 and [1,1] S^-1 [1,1]^T = 5/11.
    density = np.exp(-5 / 22) / (2 * np.pi * np.sqrt(11))
    np.testing.assert_allclose(prediction.likelihoods, [density, 0])
    posterior = prediction.condition(Detection(2, 3))
    np.testing.assert_allclose(posterior.mean, [1 + 8 / 11, 2 + 9 / 11, 3 / 11, 2 / 11])
    np.linalg.cholesky(posterior.covariance)
