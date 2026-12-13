"""Global nearest neighbour (GNN) with tentative and confirmed Kalman tracks."""

from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..model import Estimate, Model, Observation
from ..util.assignment import assignment_costs
from ..util.gaussian import Prediction
from ..util.tracks import TrackBank, association_odds, predict_tracks


class GNN:
    """Choose one joint association per scan. Each measurement can be used once."""

    def __init__(
        self, model: Model = Model(), *, confirmation_hits: int = 2, max_misses: int = 5
    ):
        self.model = model
        self.bank = TrackBank(confirmation_hits, max_misses)

    def step(self, detections: Sequence[Observation], dt: float = 1.0) -> list[Estimate]:
        """Predict all tracks, solve a global assignment, then correct matched states."""
        predicted = predict_tracks(self.bank.tracks, detections, self.model, dt)
        odds = association_odds(predicted, len(detections), self.model)
        matches = self.associate(odds)
        self.update(predicted, detections, matches)
        return self.bank.estimates()

    @staticmethod
    def associate(odds: np.ndarray) -> dict[int, int]:
        """Map track indices to detection indices. Private columns represent misses."""
        rows, columns = linear_sum_assignment(assignment_costs(odds))
        return {int(i): int(j) for i, j in zip(rows, columns, strict=True) if j < odds.shape[1]}

    def update(
        self,
        predicted: list[Prediction],
        detections: Sequence[Observation],
        matches: dict[int, int],
    ) -> None:
        """Apply one Kalman correction per hit and seed tracks from remaining observations."""
        for i, track in enumerate(self.bank.tracks):
            if i in matches:
                posterior = predicted[i].condition(detections[matches[i]])
                self.bank.record(track, posterior, hit=True)
            else:
                self.bank.record(track, predicted[i].prior, hit=False)
        used = set(matches.values())
        self.bank.finish([z for j, z in enumerate(detections) if j not in used], self.model)
