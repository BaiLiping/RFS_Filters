"""Linear and extended Kalman operations with [position, velocity] state vectors."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from bayesian_filter.distributions import Gaussian, moment_match
from bayesian_filter.filters import cartesian_update, linearized_update, predict_gaussian
from bayesian_filter.motion import ConstantVelocity

from ..model import Detection, Model, Observation, RangeBearing
from .range_bearing import cartesian, innovation, spherical, wrap

__all__ = [
    "Gaussian",
    "moment_match",
    "positions",
    "validate_scan",
    "measurements",
    "initial_state",
    "initial_covariance",
    "motion",
    "predict",
    "Projection",
    "linearized_update",
    "RangeBearingProjection",
    "Prediction",
    "project",
]


def positions(detections: Sequence[Detection], dimensions: int = 2) -> np.ndarray:
    """Keep the measurement width even for a scan with no observations."""
    return np.array([z.position(dimensions) for z in detections], dtype=float).reshape(
        -1, dimensions
    )


def validate_scan(detections: Sequence[Observation], model: Model) -> None:
    """Reject mismatched coordinate systems before changing any tracker state."""
    for z in detections:
        if model.measurement_model == "range-bearing":
            if not isinstance(z, RangeBearing):
                raise ValueError("The range-bearing model requires RangeBearing observations")
            if len(z.coordinates) != model.dimensions:
                raise ValueError("Supply elevation in 3D only")
        elif not isinstance(z, Detection):
            raise ValueError("The Cartesian model requires Detection observations")
        elif model.dimensions == 3 and z.z is None:
            raise ValueError("3D tracking requires z for every detection")


def measurements(detections: Sequence[Observation], model: Model) -> np.ndarray:
    """Preserve native sensor units through gating and likelihood evaluation."""
    validate_scan(detections, model)
    if model.measurement_model == "cartesian":
        return positions(detections, model.dimensions)
    return np.array([z.coordinates for z in detections], dtype=float).reshape(
        -1, model.dimensions
    )


def initial_state(z: Observation, model: Model) -> np.ndarray:
    """Recover a Cartesian centre for a tentative track or measurement-driven birth."""
    if isinstance(z, Detection):
        return z.initial_state(model.dimensions)
    velocity = (z.vx, z.vy, z.vz)[: model.dimensions]
    return np.array((*cartesian(z.coordinates, model), *velocity))


def initial_covariance(z: Observation, model: Model) -> np.ndarray:
    """Propagate a new track's range and angular errors through the inverse map."""
    d = model.dimensions
    covariance = np.diag([*model.measurement_variance] + [model.velocity_std**2] * d)
    if isinstance(z, RangeBearing):
        point = cartesian(z.coordinates, model)
        _, h, valid = spherical(point - model.sensor_position)
        if not valid:
            raise ValueError("Bearing is undefined on the sensor's vertical axis")
        jacobian = np.linalg.inv(h)
        covariance[:d, :d] = jacobian @ covariance[:d, :d] @ jacobian.T
    return covariance


def motion(model: Model, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Build the transition matrix F and process covariance Q for one interval."""
    cv = ConstantVelocity(model.dimensions, model.acceleration_std)
    transition = cv.matrix(dt)
    if model.process_variance is None:
        return transition, cv.process_covariance(dt)
    return transition, np.diag((*model.process_variance, *model.process_variance))


def predict(state: Gaussian, transition: np.ndarray, noise: np.ndarray) -> Gaussian:
    """Propagate the state and keep its last observation."""
    return predict_gaussian(state, transition, noise)


@dataclass(frozen=True)
class Projection:
    """A Kalman gain and conditional covariance shared by all candidate measurements."""

    prior: Gaussian
    gain: np.ndarray
    covariance: np.ndarray
    likelihoods: np.ndarray

    def condition(self, detection: Detection) -> Gaussian:
        """Update with a single measurement, using the position innovation."""
        d = self.gain.shape[1]
        residual = detection.position(d) - self.prior.mean[:d]
        return Gaussian(self.prior.mean + self.gain @ residual, self.covariance, detection)


@dataclass(frozen=True)
class RangeBearingProjection:
    """A nonlinear projection can have a different linearization for each ray."""

    prior: Gaussian
    likelihoods: np.ndarray
    updates: dict[tuple[float, ...], tuple[np.ndarray, np.ndarray]]

    def condition(self, detection: RangeBearing) -> Gaussian:
        mean, covariance = self.updates[detection.coordinates]
        return Gaussian(mean, covariance, detection)


def _range_bearing_projection(state, observations, model, diffuse):
    d = model.dimensions
    offset = state.mean[:d] - model.sensor_position
    expected, h, valid = spherical(offset)
    # A diffuse Poisson prior can cover every bearing, including the sensor
    # itself. Linearizing at its mean then gives a very poor angle prediction.
    if not valid or (
        diffuse and offset[:2] @ offset[:2] <= 9 * np.trace(state.covariance[:2, :2])
    ):
        centres = cartesian(observations, model)
        _, h, _ = spherical(centres - model.sensor_position)
        # z - [h(x_z) + H_z (m - x_z)] = H_z (x_z - m). Keeping this
        # residual in sensor units also preserves the likelihood's Jacobian.
        delta = (h @ (centres - state.mean[:d])[..., None])[..., 0]
    else:
        expected[1] = wrap(expected[1] - model.sensor_yaw)
        delta = innovation(observations, expected)
    jacobian = np.concatenate((h, np.zeros_like(h)), axis=-1)
    density, gain, posterior = linearized_update(
        state.covariance, jacobian, np.diag(model.measurement_variance), delta, model.gate
    )
    means = state.mean + (gain @ delta[..., None])[..., 0]
    covariances = np.broadcast_to(posterior, (len(observations), 2 * d, 2 * d))
    updates = {
        tuple(observations[i]): (means[i], covariances[i]) for i in np.flatnonzero(density)
    }
    return RangeBearingProjection(state, density, updates)


Prediction = Projection | RangeBearingProjection


def project(
    state: Gaussian, observations: np.ndarray, model: Model, *, diffuse: bool = False
) -> Prediction:
    """Evaluate the gated N(z; Hm, HPHᵀ + R) density for each observation.

    In Cartesian mode H selects the position coordinates. In range-bearing
    mode use the Jacobian and a wrapped azimuth innovation.
    Keep zeros outside the gate to preserve the original measurement indices.
    """
    if model.measurement_model == "range-bearing":
        return _range_bearing_projection(state, observations, model, diffuse)
    d = model.dimensions
    delta = observations - state.mean[:d]
    likelihoods, gain, posterior = cartesian_update(
        state.covariance, np.diag(model.measurement_variance), delta, model.gate
    )
    return Projection(state, gain, posterior, likelihoods)
