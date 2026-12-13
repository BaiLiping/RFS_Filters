"""Linear Gaussian operations. All means are flat vectors ordered [x, y, vx, vy]."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..model import Detection, Model


@dataclass(frozen=True)
class Gaussian:
    """State density and the most recent observation, if one has been associated."""

    mean: np.ndarray
    covariance: np.ndarray
    detection: Detection | None = None


def positions(detections: Sequence[Detection]) -> np.ndarray:
    """Always return shape (number of observations, 2), including empty scans."""
    return np.array([(z.x, z.y) for z in detections], dtype=float).reshape(-1, 2)


def motion(model: Model, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Build the transition matrix F and process covariance Q for one interval."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite, in seconds")
    transition = np.eye(4)
    transition[:2, 2:] = dt * np.eye(2)
    if model.process_variance is None:
        # The same random acceleration changes both position and velocity.
        gain = np.vstack((0.5 * dt**2 * np.eye(2), dt * np.eye(2)))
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
        residual = (detection.x, detection.y) - self.prior.mean[:2]
        return Gaussian(self.prior.mean + self.gain @ residual, self.covariance, detection)


def project(state: Gaussian, xy: np.ndarray, model: Model) -> Projection:
    """Evaluate the gated N(z; Hm, HPHᵀ + R) density for each row in xy.

    H selects the first two state coordinates, so HPHᵀ is P's top-left block.
    Keep zeros outside the gate to preserve the original measurement indices.
    """
    covariance = state.covariance
    noise = np.diag(model.measurement_variance)
    innovation = covariance[:2, :2] + noise
    # Reuse the same 2 x 2 precision matrix for the gain and every gate.
    precision = np.linalg.solve(innovation, np.eye(2))
    gain = covariance[:, :2] @ precision
    # Joseph form preserves small positive variances when a precise observation
    # updates a broad birth prior. Subtracting KHP from P loses precision here.
    residual = np.eye(4)
    residual[:, :2] -= gain
    posterior = residual @ covariance @ residual.T + gain @ noise @ gain.T
    posterior = (posterior + posterior.T) / 2

    delta = xy - state.mean[:2]
    distances = np.sum(delta * (delta @ precision), axis=1)
    normalizer = 2 * np.pi * np.sqrt(np.linalg.det(innovation))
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
