"""Properties of the simulation fixtures used to compare trackers."""

from itertools import pairwise

import numpy as np
import pytest

from rfs_filters.simulation.scenarios import SCENARIOS, generate_scenario


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_seeded_measurements_are_shuffled_observations_and_clutter(scenario):
    frames = generate_scenario(scenario, scans=8, seed=17)
    repeat = generate_scenario(scenario, scans=8, seed=17)
    assert len(frames) == len(repeat) == 8
    shuffled = False
    for frame, other in zip(frames, repeat, strict=True):
        for field in ("truth", "observations", "clutter", "measurements"):
            array = getattr(frame, field)
            assert array.ndim == 2 and array.shape[1] == (4 if field == "truth" else 2)
            assert array.dtype == np.float64
            np.testing.assert_array_equal(array, getattr(other, field))
        assert np.all((frame.clutter >= 0) & (frame.clutter < 300))
        combined = np.vstack((frame.observations, frame.clutter))
        assert sorted(map(tuple, frame.measurements)) == sorted(map(tuple, combined))
        shuffled |= not np.array_equal(frame.measurements, combined)
    assert shuffled


def test_sensor_changes_leave_truth_and_unrelated_draws_unchanged():
    original = generate_scenario("varying", seed=21)
    more_clutter = generate_scenario("varying", seed=21, clutter_rate=30.0)
    fewer_detections = generate_scenario("varying", seed=21, detection_probability=0.5)
    for frame, cluttered, sparse in zip(original, more_clutter, fewer_detections, strict=True):
        np.testing.assert_array_equal(frame.truth, cluttered.truth)
        np.testing.assert_array_equal(frame.truth, sparse.truth)
        np.testing.assert_array_equal(frame.observations, cluttered.observations)
        np.testing.assert_array_equal(frame.clutter, sparse.clutter)
        assert set(map(tuple, sparse.observations)) <= set(map(tuple, frame.observations))


@pytest.mark.parametrize("scans", [1, 2, 8, 101])
def test_crossing_is_centered_and_dynamics_hold_on_both_sides(scans):
    frames = generate_scenario("crossing", scans=scans)
    np.testing.assert_array_equal(frames[scans // 2].truth[:, :2], np.full((4, 2), 150.0))
    for previous, current in pairwise(frames):
        displacement = current.truth[:, :2] - previous.truth[:, :2]
        mean_velocity = (current.truth[:, 2:] + previous.truth[:, 2:]) / 2
        np.testing.assert_allclose(displacement, mean_velocity, atol=1e-12)


@pytest.mark.parametrize(
    ("scenario", "first"),
    [
        ("separated", [228.7, 219.5, -1.3, -0.5]),
        ("proximity", [11.3, 11.5, 1.3, 1.5]),
    ],
)
def test_noiseless_first_scan_follows_one_motion_step(scenario, first):
    frame = generate_scenario(
        scenario,
        scans=1,
        acceleration_std=0,
        detection_probability=1,
        measurement_std=0,
        clutter_rate=0,
    )[0]
    np.testing.assert_allclose(frame.truth[0], first)
    np.testing.assert_array_equal(frame.observations, frame.truth[:, :2])
    assert frame.clutter.shape == (0, 2)


def test_no_detections_and_no_clutter_give_empty_measurement_matrix():
    frame = generate_scenario("crossing", scans=1, detection_probability=0, clutter_rate=0)[0]
    assert frame.truth.shape == (4, 4)
    assert frame.observations.shape == frame.clutter.shape == frame.measurements.shape == (0, 2)


def test_varying_schedule_uses_absolute_scan_index():
    frames = generate_scenario("varying", scans=271)
    assert [len(frame.truth) for frame in frames[::30]] == [4, 3, 4, 3, 4, 3, 4, 3, 4, 5]
    assert len(frames[29].truth) == 4
    for index, position in [(60, 10), (120, 30), (180, 50), (240, 70), (270, 90)]:
        np.testing.assert_array_equal(frames[index].truth[-1], [position, position, 1, 1])


def test_crossing_varying_schedule_counts_from_the_middle():
    frames = generate_scenario("crossing-varying", scans=301)
    for sign in (-1, 1):
        counts = [len(frames[150 + sign * i].truth) for i in (0, 29, 30, 60, 90, 120, 150)]
        assert counts == [4, 4, 3, 4, 3, 4, 4]


def test_multiple_changes_replace_pairs_and_then_change_count():
    frames = generate_scenario("multiple-changes", scans=161)
    np.testing.assert_array_equal(frames[80].truth[:, 0], [155, 150, 140, 145])
    for offset in (-80, -60, -40, -20):
        y = 20 if offset == -80 else 50
        np.testing.assert_array_equal(frames[80 + offset].truth[-2:, :2], [[10, 10], [20, y]])
    for offset in (20, 40):
        np.testing.assert_array_equal(
            frames[80 + offset].truth[-2:, :2], [[250, 250], [200, 250]]
        )
    assert [len(frames[i].truth) for i in (139, 140, 159, 160)] == [4, 3, 3, 4]


@pytest.mark.parametrize(
    "invalid",
    [
        {"scenario": "unknown"},
        {"scans": 0},
        {"scans": 1.5},
        {"clutter_rate": -1},
        {"acceleration_std": np.inf},
        {"measurement_std": -0.1},
        {"detection_probability": 1.1},
        {"detection_probability": np.nan},
    ],
)
def test_invalid_parameters(invalid):
    with pytest.raises(ValueError):
        generate_scenario(**({"scenario": "crossing"} | invalid))
