"""Joint probabilistic data association (JPDA) for competing Kalman tracks."""

from collections.abc import Iterator, Sequence

import numpy as np
from scipy.special import softmax

from ..model import Estimate, Model, Observation
from ..util.assignment import assignment_costs, ranked_assignments
from ..util.gaussian import Prediction
from ..util.tracks import TrackBank, association_odds, predict_tracks


class JPDA:
    """Marginalize feasible joint events before the Kalman mixture update.

    Each connected group of gates is independent. A dense group can have
    exponentially many events, so retain at most max_events in likelihood order.
    """

    def __init__(
        self,
        model: Model = Model(),
        *,
        confirmation_hits: int = 3,
        max_misses: int = 4,
        max_events: int = 1000,
    ):
        if type(max_events) is not int or max_events < 1:
            raise ValueError("max_events must be positive")
        self.model = model
        self.bank = TrackBank(confirmation_hits, max_misses)
        self.max_events = max_events

    def step(self, detections: Sequence[Observation], dt: float = 1.0) -> list[Estimate]:
        """Compute joint association probabilities and update each track with its marginals."""
        predicted = predict_tracks(self.bank.tracks, detections, self.model, dt)
        odds = association_odds(predicted, len(detections), self.model)
        probabilities = self.associate(odds)
        self.update(predicted, detections, probabilities)
        return self.bank.estimates()

    @staticmethod
    def groups(gated: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Grow connected track/measurement groups in the bipartite gate graph."""
        pending = gated.any(axis=1)
        while pending.any():
            rows = np.zeros_like(pending)
            rows[np.argmax(pending)] = True
            while True:
                columns = gated[rows].any(axis=0)
                neighbours = gated[:, columns].any(axis=1)
                if np.array_equal(rows, neighbours):
                    break
                rows = neighbours
            pending[rows] = False
            yield np.flatnonzero(rows), np.flatnonzero(columns)

    def associate(self, odds: np.ndarray) -> np.ndarray:
        """Sum probabilities of all retained assignments using each track/detection edge."""
        marginals = np.zeros_like(odds, dtype=float)
        for tracks, measurements in self.groups(odds > 0):
            costs = assignment_costs(odds[np.ix_(tracks, measurements)])
            events = list(ranked_assignments(costs, self.max_events))
            weights = softmax([-cost for cost, _ in events])
            for weight, (_, assignment) in zip(weights, events, strict=True):
                for i, j in enumerate(assignment):
                    if j < len(measurements):  # Skip the private miss columns.
                        marginals[tracks[i], measurements[j]] += weight
        return marginals

    def update(
        self,
        predicted: list[Prediction],
        detections: Sequence[Observation],
        probabilities: np.ndarray,
    ) -> None:
        """Collapse each track's conditional densities using the joint-event marginals."""
        self.bank.apply_marginals(predicted, detections, probabilities)

        # Exclusivity makes the column sum the probability of use by any old track.
        unexplained = probabilities.sum(axis=0) < 0.5
        self.bank.finish([z for j, z in enumerate(detections) if unexplained[j]], self.model)
