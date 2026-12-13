"""Local hypotheses shared by the PMB and PMBM point-target filters.

The likelihood of an association and the existence of its target are different
quantities. Keep them separate until the filter resolves competing associations.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..model import Estimate, Model, Observation, PMBParameters
from .gaussian import Gaussian, moment_match, predict, project
from .mixture import Component, measurement_table


@dataclass(frozen=True, eq=False)
class Bernoulli:
    """One local hypothesis for one track. PMBM shares these objects across parents."""

    track_id: int
    existence: float
    state: Gaussian

    def predict(
        self, survival: float, transition: np.ndarray, noise: np.ndarray
    ) -> "Bernoulli":
        """An existing target must survive to be present in the new scan."""
        return Bernoulli(
            self.track_id, survival * self.existence, predict(self.state, transition, noise)
        )

    def estimate(self) -> Estimate:
        return Estimate(
            self.track_id, self.state.mean.copy(), self.existence, self.state.detection
        )


@dataclass(frozen=True)
class Alternatives:
    """A miss or one of the gated detections for a previously seen track."""

    miss_weight: float
    missed: Bernoulli
    hit_weights: np.ndarray
    detected: dict[int, Bernoulli]


def _miss_probability(state: Gaussian, model: Model, params: PMBParameters) -> float:
    if params.use_score_as_pd and state.detection is not None:
        # A score rounded to 1 must still allow the track to miss the next scan.
        return max(1e-12, 1 - state.detection.score)
    return 1 - model.detection_probability


def alternatives(
    track: Bernoulli,
    detections: Sequence[Observation],
    observations: np.ndarray,
    model: Model,
    params: PMBParameters,
) -> Alternatives:
    """Score the miss and each possible detection before imposing exclusivity."""
    # A miss means either absence or existence without detection.
    present_but_missed = track.existence * _miss_probability(track.state, model, params)
    miss_weight = 1 - track.existence + present_but_missed
    missed = Bernoulli(track.track_id, present_but_missed / miss_weight, track.state)

    projection = project(track.state, observations, model)
    pd = (
        np.array([z.score for z in detections])
        if params.use_score_as_pd
        else model.detection_probability
    )
    weights = track.existence * pd * projection.likelihoods
    detected = {
        int(j): Bernoulli(track.track_id, 1.0, projection.condition(detections[j]))
        for j in np.flatnonzero(weights)
    }
    return Alternatives(miss_weight, missed, weights, detected)


def new_targets(
    poisson: Sequence[Component],
    detections: Sequence[Observation],
    model: Model,
    params: PMBParameters,
    ids: Iterator[int],
) -> tuple[np.ndarray, dict[int, Bernoulli]]:
    """Score the first-detection-or-clutter alternative for each measurement.

    Several previously undetected Gaussian components can explain one observation.
    Match their moments to obtain a single Bernoulli conditional on that observation.
    """
    if params.poisson_gate is not None:
        model = replace(model, gate=params.poisson_gate)
    projections, weights = measurement_table(
        poisson, detections, model, use_score_as_pd=params.use_score_as_pd
    )
    evidence = weights.sum(axis=0)
    total = evidence + model.clutter_density
    newborn = {}
    for j in np.flatnonzero(evidence):
        sources = np.flatnonzero(weights[:, j])
        states = [projections[i].condition(detections[j]) for i in sources]
        state = moment_match(states, weights[sources, j])
        existence = evidence[j] / total[j]
        if detections[j].score > params.confidence_threshold:
            existence = 1.0
        newborn[int(j)] = Bernoulli(next(ids), float(existence), state)
    return total, newborn


def undetected(
    poisson: Sequence[Component], model: Model, params: PMBParameters
) -> list[Component]:
    """Thin the Poisson intensity by missed detection and discard negligible mass."""
    remaining = []
    for component in poisson:
        weight = component.weight * _miss_probability(component.state, model, params)
        if weight > params.poisson_threshold:
            remaining.append(Component(weight, component.state))
    return remaining
