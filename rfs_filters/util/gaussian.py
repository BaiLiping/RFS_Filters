"""Linear and extended Kalman operations with [position, velocity] state vectors."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..model import Detection, Model, Observation, RangeBearing
from .range_bearing import cartesian, innovation, spherical, wrap


@dataclass(frozen=True)
class Gaussian:
    """State density and the most recent observation, if one has been associated."""

    mean: np.ndarray
    covariance: np.ndarray
    detection: Observation | None = None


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
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite, in seconds")
    d = model.dimensions
    transition = np.eye(2 * d)
    transition[:d, d:] = dt * np.eye(d)
    if model.process_variance is None:
        # The same random acceleration changes both position and velocity.
        gain = np.vstack((0.5 * dt**2 * np.eye(d), dt * np.eye(d)))
        noise = model.acceleration_std**2 * (gain @ gain.T)
    else:
        noise = np.diag((*model.process_variance, *model.process_variance))
    return transition, noise


def predict(state: Gaussian, transition: np.ndarray, noise: np.ndarray) -> Gaussian:
    """Propagate a single state density while retaining its last observed metadata."""
    return Gaussian(
        transition @ state.mean,
        transition @ state.covariance @ transition.T + noise,
        state.detection,
    )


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


def linearized_update(covariance, jacobian, noise, delta, gate):
    """Return gated likelihoods, EKF gains and Joseph covariances.

    Leading dimensions broadcast. The final two axes of the Jacobian are
    measurement and state. Callers handle periodic residuals before gating.
    """
    cross = covariance @ jacobian.swapaxes(-1, -2)
    innovation_cov = jacobian @ cross + noise
    precision = np.linalg.inv(innovation_cov)
    gain = cross @ precision
    residual = np.eye(covariance.shape[-1]) - gain @ jacobian
    posterior = residual @ covariance @ residual.swapaxes(
        -1, -2
    ) + gain @ noise @ gain.swapaxes(-1, -2)
    distance = np.einsum("...i,...ij,...j->...", delta, precision, delta)
    log_det = np.linalg.slogdet(innovation_cov)[1]
    log_scale = delta.shape[-1] * np.log(2 * np.pi) + log_det
    density = np.where(distance <= gate, np.exp(-0.5 * (log_scale + distance)), 0.0)
    return density, gain, (posterior + posterior.swapaxes(-1, -2)) / 2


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
    covariance = state.covariance
    noise = np.diag(model.measurement_variance)
    innovation = covariance[:d, :d] + noise
    # Reuse the same precision matrix for the gain and every gate.
    precision = np.linalg.solve(innovation, np.eye(d))
    gain = covariance[:, :d] @ precision
    # Joseph form preserves small positive variances when a precise observation
    # updates a broad birth prior. Subtracting KHP from P loses precision here.
    residual = np.eye(2 * d)
    residual[:, :d] -= gain
    posterior = residual @ covariance @ residual.T + gain @ noise @ gain.T
    posterior = (posterior + posterior.T) / 2

    delta = observations - state.mean[:d]
    distances = np.sum(delta * (delta @ precision), axis=1)
    normalizer = (2 * np.pi) ** (d / 2) * np.sqrt(np.linalg.det(innovation))
    likelihoods = np.where(distances <= model.gate, np.exp(-0.5 * distances) / normalizer, 0)
    return Projection(state, gain, posterior, likelihoods)


def moment_match(states: Sequence[Gaussian], weights: Sequence[float]) -> Gaussian:
    """Replace a mixture by a Gaussian with the same first and second moments."""
    probabilities = np.asarray(weights, dtype=float)
    total = probabilities.sum()
    if not total > 0 or np.any(probabilities < 0) or len(states) != len(weights):
        raise ValueError(
            "Moment matching needs one nonnegative weight per state and positive mass"
        )
    if len(states) == 1:
        return states[0]

    probabilities = probabilities / total
    means = np.stack([state.mean for state in states])
    mean = probabilities @ means
    # The between-hypothesis spread matters when two associations disagree.
    delta = means - mean
    within = np.stack([state.covariance for state in states])
    covariance = np.einsum("i,ijk->jk", probabilities, within) + delta.T @ (
        probabilities[:, None] * delta
    )
    # Keep one coherent box (size, orientation and score) from the strongest
    # component. A dominant missed detection carries the preceding box forward.
    strongest = states[int(np.argmax(probabilities))]
    return Gaussian(mean, covariance, strongest.detection)
