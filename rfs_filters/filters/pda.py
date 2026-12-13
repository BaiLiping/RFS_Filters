"""Probabilistic data association (PDA) with independent gates per track."""

from collections.abc import Sequence

import numpy as np

from ..model import Estimate, Model, Observation
from ..util.gaussian import Prediction
from ..util.tracks import TrackBank, association_odds, predict_tracks


class PDA:
    """Update each track with a mixture of the miss and all gated detections."""

    def __init__(
        self, model: Model = Model(), *, confirmation_hits: int = 2, max_misses: int = 5
    ):
        self.model = model
        self.bank = TrackBank(confirmation_hits, max_misses)

    def step(self, detections: Sequence[Observation], dt: float = 1.0) -> list[Estimate]:
        """Predict, compute per-track probabilities and collapse each posterior mixture."""
        predicted = predict_tracks(self.bank.tracks, detections, self.model, dt)
        odds = association_odds(predicted, len(detections), self.model)
        # Give confirmed tracks first use of their gates. Otherwise one observation
        # can continually confirm new tentative tracks alongside a mature track.
        confirmed = np.array(
            [t.hits >= self.bank.confirmation_hits for t in self.bank.tracks], dtype=bool
        )
        reserved = np.any(odds[confirmed] > 0, axis=0)
        odds[np.ix_(~confirmed, reserved)] = 0
        probabilities = self.associate(odds)
        self.update(predicted, detections, probabilities)
        return self.bank.estimates()

    @staticmethod
    def associate(odds: np.ndarray) -> np.ndarray:
        """Normalize each row independently. The omitted miss has relative weight one."""
        return odds / (1 + odds.sum(axis=1, keepdims=True))

    def update(
        self,
        predicted: list[Prediction],
        detections: Sequence[Observation],
        probabilities: np.ndarray,
    ) -> None:
        """Soft Kalman updates allow the same detection to contribute to multiple tracks."""
        self.bank.apply_marginals(predicted, detections, probabilities)

        # A gated observation already participates in at least one PDA mixture.
        unexplained = ~np.any(probabilities > 0, axis=0)
        self.bank.finish([z for j, z in enumerate(detections) if unexplained[j]], self.model)
