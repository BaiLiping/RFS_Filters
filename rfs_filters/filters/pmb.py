"""Track-oriented Poisson multi-Bernoulli filtering with sum-product association."""

from collections.abc import Sequence
from itertools import count

import numpy as np

from ..model import Estimate, Model, Observation, PMBParameters
from ..util.bernoulli import Alternatives, Bernoulli, alternatives, new_targets, undetected
from ..util.gaussian import measurements, moment_match, motion
from ..util.mixture import Component, births, propagate


class PMB:
    """Approximate the posterior by one multi-Bernoulli using track marginals.

    The Poisson part describes targets never seen. Each previously detected
    target has its own Bernoulli existence probability and Gaussian state.
    """

    def __init__(
        self,
        model: Model = Model(),
        *,
        params: PMBParameters = PMBParameters(extraction_threshold=0.8),
        max_iterations: int = 3000,
        tolerance: float = 1e-8,
    ):
        if type(max_iterations) is not int or max_iterations < 1 or not 0 < tolerance < np.inf:
            raise ValueError("Belief propagation needs positive max_iterations and tolerance")
        self.model = model
        self.params = params
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.converged = True
        self.poisson: list[Component] = []
        self.tracks: list[Bernoulli] = []
        self.ids = count(1)
        self.initial = True

    def step(self, detections: Sequence[Observation], dt: float = 1.0) -> list[Estimate]:
        """Run prediction, association, track-oriented reduction and extraction."""
        self.predict(detections, dt)
        self.update(detections)
        return self.extract_states()

    def predict(self, detections: Sequence[Observation], dt: float) -> None:
        """Propagate the Poisson and Bernoulli parts and add the birth intensity."""
        transition, noise = motion(self.model, dt)
        survival = self.model.survival_probability
        newborn = births(self.model, detections, self.initial)
        self.poisson = propagate(self.poisson, survival, transition, noise) + newborn
        self.tracks = [t.predict(survival, transition, noise) for t in self.tracks]
        self.initial = False

    def update(self, detections: Sequence[Observation]) -> None:
        """A measurement can belong to an existing track, a new target or clutter."""
        observations = measurements(detections, self.model)
        choices = [
            alternatives(t, detections, observations, self.model, self.params)
            for t in self.tracks
        ]
        new_weights, newborn = new_targets(
            self.poisson, detections, self.model, self.params, self.ids
        )
        self.poisson = undetected(self.poisson, self.model, self.params)

        misses = np.array([choice.miss_weight for choice in choices])
        hits = np.array([choice.hit_weights for choice in choices]).reshape(
            len(choices), len(detections)
        )
        existing, unused = self.belief_propagation(misses, hits, new_weights)
        self.tracks = self.tomb(choices, existing, newborn, unused)

    def belief_propagation(
        self, misses: np.ndarray, hits: np.ndarray, new_weights: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Approximate marginals by passing messages on the association graph.

        Rows represent old tracks and columns represent measurements. The first
        column of the returned track marginals is the probability of a miss.
        The second result gives P(no old track uses z_j) for each measurement.
        """
        self.converged = True
        if hits.size == 0:
            return np.ones((len(misses), 1 + len(new_weights))), np.ones_like(new_weights)

        # A message excludes the recipient's contribution. Keep the previous
        # array intact until the convergence check has compared both iterations.
        to_track = np.ones_like(hits, dtype=float)
        for _ in range(self.max_iterations):
            weighted = hits * to_track
            other_hits = weighted.sum(axis=1, keepdims=True) - weighted
            to_measurement = hits / (misses[:, None] + other_hits)
            competitors = to_measurement.sum(axis=0) - to_measurement
            updated = 1 / (new_weights + competitors)
            change = np.max(np.abs(updated - to_track) / np.maximum(1, np.abs(updated)))
            to_track = updated
            if change <= self.tolerance:
                break
        else:
            self.converged = False

        existing = np.column_stack((misses, hits * to_track))
        existing /= existing.sum(axis=1, keepdims=True)
        # If we hit the iteration limit, row and column beliefs may still disagree.
        # Cap overallocated columns and give removed mass back to each track's miss.
        assigned = existing[:, 1:]
        assigned /= np.maximum(1.0, assigned.sum(axis=0))
        existing[:, 0] = np.maximum(0.0, 1 - assigned.sum(axis=1))
        unused = np.maximum(0.0, 1 - assigned.sum(axis=0))
        return existing, unused

    def tomb(
        self,
        choices: list[Alternatives],
        existing: np.ndarray,
        newborn: dict[int, Bernoulli],
        unused: np.ndarray,
    ) -> list[Bernoulli]:
        """Track-oriented marginal multi-Bernoulli (TOMB) approximation.

        Marginalize existence first, then condition the state mixture on existence.
        A new Bernoulli contributes only if no previous track used its detection.
        """
        tracks = []
        for choice, probabilities in zip(choices, existing, strict=True):
            weights = [probabilities[0] * choice.missed.existence]
            states = [choice.missed.state]
            for j, hit in choice.detected.items():
                weights.append(probabilities[j + 1])
                states.append(hit.state)
            existence = min(1.0, sum(weights))
            if existence > self.params.existence_threshold:
                state = moment_match(states, weights)
                tracks.append(Bernoulli(choice.missed.track_id, existence, state))

        for j, new in newborn.items():
            existence = unused[j] * new.existence
            if existence > self.params.existence_threshold:
                tracks.append(Bernoulli(new.track_id, existence, new.state))
        return tracks

    def extract_states(self) -> list[Estimate]:
        """Report tracks whose marginal existence exceeds the reporting threshold."""
        return [
            t.estimate() for t in self.tracks if t.existence > self.params.extraction_threshold
        ]
