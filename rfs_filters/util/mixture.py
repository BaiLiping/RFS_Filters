"""Small Gaussian-mixture operations used by the intensity and Poisson filters."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..model import Detection, Model
from .gaussian import Gaussian, Projection, moment_match, positions, predict, project


@dataclass(frozen=True)
class Component:
    """One intensity term. Its weight is expected target count, not a probability."""

    weight: float
    state: Gaussian


def births(model: Model, detections: Sequence[Detection], initial: bool) -> list[Component]:
    """Build either a diffuse spatial prior or measurement-driven birth components."""
    # Validate before advancing even a zero-birth tracker on an incomplete scan.
    if model.dimensions == 3 and any(detection.z is None for detection in detections):
        raise ValueError("3D tracking requires z for every detection")
    birth = model.birth
    rate = birth.initial_rate if initial else birth.rate
    if rate == 0:
        return []
    d = model.dimensions
    covariance = np.diag([birth.position_std**2] * d + [model.velocity_std**2] * d)
    if birth.centers:
        centers = birth.centers if initial else birth.centers[:1]
        return [
            Component(
                rate / len(centers),
                Gaussian(np.array([*center, *birth.velocity], dtype=float), covariance),
            )
            for center in centers
        ]

    # In real scenes a detector supplies the location and an initial velocity.
    return [Component(rate, Gaussian(z.initial_state(d), covariance, z)) for z in detections]


def propagate(
    components: Sequence[Component], survival: float, transition: np.ndarray, noise: np.ndarray
) -> list[Component]:
    """Apply survival to each component's mass and motion to its density."""
    return [
        Component(c.weight * survival, predict(c.state, transition, noise))
        for c in components
        if c.weight * survival > 0
    ]


def measurement_table(
    components: Sequence[Component],
    detections: Sequence[Detection],
    model: Model,
    *,
    use_score_as_pd: bool = False,
) -> tuple[list[Projection], np.ndarray]:
    """Cache Kalman projections and return p_D w_i g(z_j | i) by component and detection."""
    observations = positions(detections, model.dimensions)
    projections = [project(c.state, observations, model) for c in components]
    table = np.empty((len(components), len(detections)))
    for i, (component, projection) in enumerate(zip(components, projections, strict=True)):
        table[i] = component.weight * projection.likelihoods
    pd = (
        np.array([z.score for z in detections])
        if use_score_as_pd
        else model.detection_probability
    )
    return projections, pd * table


def detected_components(
    projections: Sequence[Projection], detections: Sequence[Detection], weights: np.ndarray
) -> list[Component]:
    """Only materialize positive-weight updates inside the gate."""
    return [
        Component(float(weights[i, j]), projections[i].condition(detections[j]))
        for i, j in zip(*np.nonzero(weights > 0), strict=True)
    ]


def prune_and_merge(
    components: Sequence[Component], threshold: float, merge_gate: float, limit: int
) -> list[Component]:
    """Prune small terms, merge neighbours of each peak, then cap by merged weight.

    The gate uses the *candidate's* covariance as in the original GM-PHD code.
    Merging preserves total mass and accounts for the spread of component means.
    """
    retained = sorted((c for c in components if c.weight > threshold), key=lambda c: -c.weight)
    if not retained:
        return []

    means = np.stack([c.state.mean for c in retained])
    covariances = np.stack([c.state.covariance for c in retained])
    remaining = np.arange(len(retained))
    merged = []
    while remaining.size:
        peak = remaining[0]
        delta = means[remaining] - means[peak]
        scaled = np.linalg.solve(covariances[remaining], delta[..., None])[..., 0]
        close = np.sum(delta * scaled, axis=1) <= merge_gate
        cluster = [retained[i] for i in remaining[close]]
        weights = [c.weight for c in cluster]
        state = moment_match([c.state for c in cluster], weights)
        merged.append(Component(sum(weights), state))
        remaining = remaining[~close]
    return sorted(merged, key=lambda c: -c.weight)[:limit]
