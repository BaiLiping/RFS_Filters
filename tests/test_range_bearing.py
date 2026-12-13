"""Nonlinear likelihoods, initialization, sensor conventions and end-to-end tracking."""

import csv
import sys
from math import pi

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from rfs_filters import FILTERS, BirthModel, Detection, Model, RangeBearing, make_filter
from rfs_filters.util.gaussian import Gaussian, initial_covariance, measurements, project
from rfs_filters.util.range_bearing import cartesian, innovation, observe, spherical
from simulation.__main__ import main
from simulation.scenarios import generate_scenario


def sensor(d, **kwargs):
    return Model(
        dimensions=d,
        measurement_model="range-bearing",
        sensor_position=(12, -9, 8)[:d],
        sensor_yaw=-0.75,
        **kwargs,
    )


@pytest.mark.parametrize("d", [2, 3])
def test_forward_inverse_and_jacobian(d):
    model = sensor(d)
    x = np.array([4.0, -6.0, -1.0])[:d]
    z = observe(x, model)
    expected = [
        np.linalg.norm(x - model.sensor_position),
        np.arctan2(3, -8) + 0.75,
        np.arctan2(-9, np.hypot(8, 3)),
    ][:d]
    np.testing.assert_allclose(innovation(z, expected), 0, atol=1e-14)
    np.testing.assert_allclose(cartesian(z, model), x)
    _, h, valid = spherical(x - model.sensor_position)
    assert valid
    numeric = (
        np.stack(
            [
                innovation(observe(x + dx, model), observe(x - dx, model))
                for dx in 1e-5 * np.eye(d)
            ],
            axis=1,
        )
        / 2e-5
    )
    np.testing.assert_allclose(h, numeric, atol=2e-9)
    j = np.linalg.inv(numeric)
    noise = np.diag(model.measurement_variance)
    np.testing.assert_allclose(
        initial_covariance(RangeBearing(*z), model)[:d, :d], j @ noise @ j.T, atol=1e-8
    )


@pytest.mark.parametrize("d", [2, 3])
def test_correlated_ekf_closes_across_azimuth_cut(d):
    model = sensor(d)
    z = np.array([25.0, pi - 0.01, 0.3])[:d]
    mean = np.r_[cartesian(z, model), np.ones(d)]
    a = np.random.default_rng(42).normal(scale=0.15, size=(2 * d, 2 * d))
    p = a @ a.T
    state = Gaussian(mean, p)
    hit = RangeBearing(*[25.3, -pi + 0.02, 0.29][:d])
    far = RangeBearing(*[25.3, 0, 0.29][:d])
    projection = project(state, measurements([hit, far], model), model)
    h = np.column_stack((spherical(mean[:d] - model.sensor_position)[1], np.zeros((d, d))))
    delta = np.array([0.3, 0.03, -0.01])[:d]
    s = h @ p @ h.T + np.diag(model.measurement_variance)
    expected = multivariate_normal.pdf(delta, cov=s)
    np.testing.assert_allclose(projection.likelihoods, [expected, 0])
    gain = np.linalg.solve(s, h @ p).T
    updated = projection.condition(hit)
    np.testing.assert_allclose(updated.mean, mean + gain @ delta)
    np.testing.assert_allclose(updated.covariance, p - gain @ s @ gain.T)
    np.linalg.cholesky(updated.covariance)
    assert updated.detection is hit


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("name", FILTERS)
def test_all_modes_track_a_ray_in_the_world_frame(name, d):
    model = sensor(d, birth=BirthModel(centers=(), initial_rate=0.5, rate=0.05, position_std=1))
    tracker = make_filter(name, model=model)
    assert tracker.step([]) == []
    velocity = np.array([0.5, -0.5, 0.3])[:d]
    for i in range(5):
        xyz = np.array([21.0, 12.0, 3.0])[:d] + i * velocity
        z = RangeBearing(
            *observe(xyz, model),
            vx=velocity[0],
            vy=velocity[1],
            vz=velocity[2] if d == 3 else 0,
        )
        estimates = tracker.step([z])
    assert len(estimates) == 1
    np.testing.assert_allclose(estimates[0].mean, np.r_[xyz, velocity], atol=1e-10)
    assert isinstance(estimates[0].detection, RangeBearing)
    assert all(np.isfinite(e.mean).all() for e in tracker.step([]))


@pytest.mark.parametrize("d", [2, 3])
def test_axis_prior_uses_inverse_linearization_with_correct_density_units(d):
    origin = (0.0,) * d
    model = Model(
        dimensions=d,
        measurement_model="range-bearing",
        birth=BirthModel(centers=(origin,), position_std=50),
    )
    scan = [RangeBearing(*[100, 0, 0][:d]), RangeBearing(*[100, pi / 2, 0][:d])]
    prior = Gaussian(np.zeros(2 * d), np.diag([2500.0] * d + [1.0] * d))
    projection = project(prior, measurements(scan, model), model, diffuse=True)
    # At zero elevation, d(xyz)/d(range,az,el) has determinant r^(d-1).
    cart_cov = np.diag([2501] + [2500 + (100 * pi / 180) ** 2] * (d - 1))
    density = multivariate_normal.pdf([100] + [0] * (d - 1), cov=cart_cov) * 100 ** (d - 1)
    np.testing.assert_allclose(projection.likelihoods, [density, density])
    for z in scan:
        updated = projection.condition(z)
        np.testing.assert_allclose(
            updated.mean[:d], cartesian(z.coordinates, model) * 2500 / 2501, atol=1e-10
        )
    tracker = make_filter("pmbm", model=model)
    assert len(tracker.step(scan)) == 2
    tracker.step([])


@pytest.mark.parametrize("name", FILTERS)
def test_type_and_dimension_errors_leave_initial_scan_available(name):
    for d, incorrect in ((2, RangeBearing(1, 0, 0)), (3, RangeBearing(1, 0))):
        tracker = make_filter(name, model=sensor(d))
        with pytest.raises(ValueError, match="elevation"):
            tracker.step([incorrect])
        with pytest.raises(ValueError, match="RangeBearing"):
            tracker.step([Detection(0, 0)])
        if hasattr(tracker, "initial"):
            assert tracker.initial
    with pytest.raises(ValueError, match="Cartesian"):
        make_filter(name).step([RangeBearing(1, 2)])


@pytest.mark.parametrize(
    "args", [(0, 1), (-1, 1), (np.nan, 1), (1, np.inf), (1, 0, pi / 2), (2, 0, -1.7)]
)
def test_invalid_ray(args):
    with pytest.raises(ValueError):
        RangeBearing(*args)


def test_invalid_sensor():
    for kwargs in (
        {"sensor_position": (1, 2, 3)},
        {"sensor_yaw": np.nan},
        {"measurement_model": "radians"},
    ):
        with pytest.raises(ValueError):
            Model(**kwargs)
    with pytest.raises(ValueError):
        observe([12, -9, 10], sensor(3))


@pytest.mark.parametrize("d", [2, 3])
def test_simulation_sensor_noise_and_cli(d, tmp_path, monkeypatch):
    common = dict(
        scans=6, seed=10, dimensions=d, measurement_std=0.0, detection_probability=1.0
    )
    planar = generate_scenario("crossing", **common)
    angular = generate_scenario(
        "crossing", measurement_model="range-bearing", angle_std=0.0, **common
    )
    model = Model(dimensions=d, measurement_model="range-bearing")
    for a, b in zip(planar, angular, strict=True):
        np.testing.assert_array_equal(a.truth, b.truth)
        np.testing.assert_allclose(cartesian(b.observations, model), a.observations)
        assert np.all(np.abs(b.clutter[:, 1]) <= pi)
    output = tmp_path / "scores.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rfs-simulate",
            "--dimensions",
            str(d),
            "--measurement-model",
            "range-bearing",
            "--filters",
            "all",
            "--scans",
            "6",
            "--output",
            str(output),
        ],
    )
    main()
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(FILTERS) * 6
    assert {row["measurement_model"] for row in rows} == {"range-bearing"}
    assert {int(row["dimensions"]) for row in rows} == {d}
    assert all(np.isfinite(float(row["gospa"])) for row in rows)
