"""Common track counters and Gaussian hypotheses for GNN, PDA and JPDA."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import count

import numpy as np

from ..model import Detection, Estimate, Model
from .gaussian import Gaussian, Projection, moment_match, motion, positions, predict, project


@dataclass
class Track:
    """A tentative track accumulates hit evidence until it is confirmed."""

    track_id: int
    state: Gaussian
    hits: int
    misses: int = 0


class TrackBank:
    """Maintain the same confirmation and deletion rules across association methods."""

    def __init__(self, confirmation_hits: int, max_misses: int):
        if not all(type(n) is int and n >= 1 for n in (confirmation_hits, max_misses)):
            raise ValueError("confirmation_hits and max_misses must be positive")
        self.confirmation_hits = confirmation_hits
        self.max_misses = max_misses
        self.tracks: list[Track] = []
        self.ids = count(1)

    def record(self, track: Track, state: Gaussian, hit: bool) -> None:
        """Before confirmation a miss removes a hit. Afterwards use a miss counter."""
        track.state = state
        if track.hits < self.confirmation_hits:
            track.hits += 1 if hit else -1
        else:
            track.misses = max(0, track.misses + (-1 if hit else 1))

    def finish(self, unassigned: Sequence[Detection], model: Model) -> None:
        """Remove expired tracks before assigning fresh IDs to unexplained observations."""
        self.tracks = [t for t in self.tracks if t.hits > 0 and t.misses < self.max_misses]
        covariance = np.diag(
            [*model.measurement_variance] + [model.velocity_std**2] * model.dimensions
        )
        for z in unassigned:
            state = Gaussian(z.initial_state(model.dimensions), covariance, z)
            self.tracks.append(Track(next(self.ids), state, 1))

    def apply_marginals(
        self,
        predicted: list[Projection],
        detections: Sequence[Detection],
        probabilities: np.ndarray,
    ) -> None:
        """PDA and JPDA count a hit when detection is more likely than a miss."""
        for track, prediction, row in zip(self.tracks, predicted, probabilities, strict=True):
            posterior = marginal_state(prediction, detections, row)
            self.record(track, posterior, hit=row.sum() > 0.5)

    def estimates(self) -> list[Estimate]:
        """Only confirmed tracks enter the output set."""
        return [
            Estimate(t.track_id, t.state.mean.copy(), 1.0, t.state.detection)
            for t in self.tracks
            if t.hits >= self.confirmation_hits
        ]


def predict_tracks(
    tracks: Sequence[Track], detections: Sequence[Detection], model: Model, dt: float
) -> list[Projection]:
    """Apply one constant-velocity step and build the measurement gate for each track."""
    transition, noise = motion(model, dt)
    observations = positions(detections, model.dimensions)
    return [
        project(predict(track.state, transition, noise), observations, model)
        for track in tracks
    ]


def association_odds(projections: list[Projection], count: int, model: Model) -> np.ndarray:
    """Return p_D g(z|x) relative to a miss and an independent clutter observation."""
    pd = model.detection_probability
    density = np.array([p.likelihoods for p in projections]).reshape(len(projections), count)
    return pd * density / ((1 - pd) * model.clutter_density)


def marginal_state(
    prediction: Projection, detections: Sequence[Detection], probabilities: np.ndarray
) -> Gaussian:
    """PDA and JPDA use the same moment matching once their marginals are known."""
    indices = np.flatnonzero(probabilities)
    states = [prediction.prior] + [prediction.condition(detections[j]) for j in indices]
    missed = max(0.0, 1 - probabilities.sum())
    return moment_match(states, [missed, *probabilities[indices]])
