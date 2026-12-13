"""Spatial tracking, including vertical ambiguity and compatibility with planar inputs."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from nuScenes.__main__ import main as run_nuscenes
from nuScenes.settings import load_settings
from rfs_filters import FILTERS, BirthModel, Detection, Model, make_filter
from rfs_filters.util.gaussian import Gaussian, motion, positions, project
from rfs_filters.util.gospa import calculate_gospa
from rfs_filters.util.mixture import births
from simulation.__main__ import main as run_simulation
from simulation.scenarios import SCENARIOS, generate_scenario


def test_planar_arguments_keep_their_meaning_with_optional_height():
    detection = Detection(1, 2, 3, 4, 0.6, z=20, vz=-1)
    assert detection.score == 0.6
    np.testing.assert_array_equal(detection.initial_state(2), [1, 2, 3, 4])
    np.testing.assert_array_equal(detection.initial_state(3), [1, 2, 20, 3, 4, -1])
    assert Model().dimensions == 2
    assert Model().birth == BirthModel()
    assert positions([], 3).shape == (0, 3)
    assert Model(dimensions=3).clutter_density == 10 / 300**3


@pytest.mark.parametrize("name", FILTERS)
def test_all_filters_distinguish_same_xy_by_height_and_use_vertical_velocity(name):
    model = Model(
        dimensions=3,
        birth=BirthModel(centers=(), initial_rate=1.0, rate=0.05, position_std=0.8),
    )
    tracker = make_filter(name, model=model)
    assert tracker.step([]) == []
    for i in range(5):
        # Reverse the order every scan. The horizontal coordinates never separate.
        observations = [Detection(0, 0, z=sign * (10 + i), vz=sign) for sign in (-1, 1)]
        estimates = tracker.step(observations[:: (-1) ** i])
        if i >= 2:
            by_height = sorted(estimates, key=lambda e: e.mean[2])
            assert len(by_height) == 2
            np.testing.assert_allclose(
                [e.mean for e in by_height], [z.initial_state(3) for z in observations]
            )
            if by_height[0].track_id is not None:
                assert [e.track_id for e in by_height] == [1, 2]
    # The next miss must be a well-formed 3D scan, too.
    for estimate in tracker.step([], dt=0.5):
        assert estimate.mean.shape == (6,)
        assert abs(estimate.mean[2]) == pytest.approx(14.5)


@pytest.mark.parametrize("name", FILTERS)
def test_missing_height_rejected_before_advancing_filter(name):
    model = Model(
        dimensions=3, birth=BirthModel(centers=(), rate=0, initial_rate=1, position_std=1)
    )
    tracker = make_filter(name, model=model)
    first = Detection(10, 4, z=8, vz=1)
    tracker.step([first])
    with pytest.raises(ValueError, match="requires z"):
        tracker.step([first, Detection(5, 6)])
    tracker.step([Detection(10, 4, z=9)])
    estimates = tracker.step([Detection(10, 4, z=10)])
    assert estimates
    np.testing.assert_allclose(estimates[0].mean, [10, 4, 10, 0, 0, 1], atol=1e-12)


def test_3d_innovation_density_gate_and_conditional_covariance():
    model = Model(dimensions=3, measurement_variance=(1, 2, 3), gate=9)
    rng = np.random.default_rng(42)
    a = rng.normal(size=(6, 6))
    covariance = a @ a.T
    state = Gaussian(np.arange(6.0), covariance)
    observation = Detection(1, 1, z=3)
    points = positions([observation, Detection(1, 1, z=-100)], 3)
    prediction = project(state, points, model)
    h = np.eye(3, 6)
    s = h @ covariance @ h.T + np.diag(model.measurement_variance)
    expected = multivariate_normal.pdf(points[0], mean=h @ state.mean, cov=s)
    np.testing.assert_allclose(prediction.likelihoods, [expected, 0])
    gain = np.linalg.solve(s, h @ covariance).T
    updated = prediction.condition(observation)
    np.testing.assert_allclose(updated.mean, state.mean + gain @ (points[0] - h @ state.mean))
    np.testing.assert_allclose(updated.covariance, covariance - gain @ s @ gain.T)
    assert np.all(np.linalg.eigvalsh(updated.covariance) > 0)


def test_3d_birth_priors_process_noise_and_elapsed_time():
    model = Model(
        dimensions=3,
        acceleration_std=2,
        birth=BirthModel(
            centers=((1, 2, 3), (3, 4, 5)), velocity=(0, 0, -2), initial_rate=3, rate=0.3
        ),
    )
    a, b = births(model, [], True)
    assert a.weight == b.weight == 1.5
    assert a.state.covariance.shape == (6, 6)
    assert births(model, [], False)[0].weight == 0.3
    f, q = motion(model, dt=0.5)
    np.testing.assert_array_equal(f @ a.state.mean, [1, 2, 2, 0, 0, -2])
    np.testing.assert_allclose(q, np.kron([[0.0625, 0.25], [0.25, 1]], np.eye(3)))
    _, override = motion(Model(dimensions=3, process_variance=(0, 1, 2)), dt=2)
    np.testing.assert_array_equal(override, np.diag([0, 1, 2] * 2))
    assert Model(dimensions=3).birth.velocity == (0, 0, 0)


def test_gospa_counts_height_but_ignores_velocity():
    score = calculate_gospa([[0, 0, 1]], [[0, 0, 5, 3, 4, -1]], dimensions=3)
    assert score.distance == 4 and score.localization == 16
    assert calculate_gospa([], [0, 0, 1], dimensions=3).false == 50
    with pytest.raises(ValueError):
        calculate_gospa([1, 2], [], dimensions=3)


@pytest.mark.parametrize(
    "invalid",
    [
        {"dimensions": 1},
        {"dimensions": 3.0},
        {"dimensions": 4},
        {"dimensions": 3, "measurement_variance": (1, 2)},
        {"dimensions": 3, "process_variance": (1, 2)},
        {"dimensions": 3, "birth": BirthModel(centers=((1, 2),))},
        {"birth": BirthModel(centers=((1, 2, 3),))},
    ],
)
def test_mixed_dimensions_rejected(invalid):
    with pytest.raises(ValueError):
        Model(**invalid)


def test_invalid_vertical_inputs():
    with pytest.raises(ValueError):
        BirthModel(centers=((1, 2, 3),), velocity=(0, 0))
    for options in ({"z": np.nan}, {"z": 1, "vz": np.inf}, {"vz": 1}):
        with pytest.raises(ValueError):
            Detection(0, 0, **options)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_3d_scenario_preserves_schedule_and_empty_measurement_width(scenario):
    planar = generate_scenario(scenario, scans=271)
    spatial = generate_scenario(
        scenario, scans=271, dimensions=3, detection_probability=0, clutter_rate=0
    )
    for a, b in zip(planar, spatial, strict=True):
        assert b.truth.shape == (len(a.truth), 6)
        assert b.measurements.shape == (0, 3)
    if scenario == "crossing":
        np.testing.assert_array_equal(spatial[135].truth[:, :3], np.full((4, 3), 150))


def test_spatial_simulation_cli(tmp_path, monkeypatch):
    output = tmp_path / "spatial.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rfs-simulate",
            "--dimensions",
            "3",
            "--scans",
            "6",
            "--filters",
            "all",
            "--output",
            str(output),
        ],
    )
    run_simulation()
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6 * len(FILTERS)
    assert {row["dimensions"] for row in rows} == {"3"}
    assert all(np.isfinite(float(row["gospa"])) for row in rows)


def test_nuscenes_3d_tracks_height_through_a_miss(tmp_path, monkeypatch):
    examples = Path(__file__).parents[1] / "nuScenes/examples"
    data = json.loads((examples / "detections.json").read_text())
    data["results"]["frame-1"][0]["translation"][2] = 1.4
    source = tmp_path / "boxes.json"
    source.write_text(json.dumps(data))
    output = tmp_path / "results.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rfs-nuscenes",
            "--index",
            str(examples / "dataset_info.json"),
            "--split",
            "demo",
            "--detections",
            str(source),
            "--output",
            str(output),
            "--dimensions",
            "3",
        ],
    )
    run_nuscenes()
    frames = json.loads(output.read_text())["results"]
    z1, z2 = [frames[key][0]["translation"][2] for key in ("frame-1", "frame-2")]
    assert 0.8 < z1 < 1.4
    assert z2 > z1
    assert frames["frame-2"][0]["velocity"] == [2, 0]
    assert (
        load_settings(dimensions=3)["car"].tracker("pmbm").model.clutter_density == 10 / 100_000
    )
