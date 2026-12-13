"""Poisson multi-Bernoulli mixture filter and its single-hypothesis GNN-PMB case."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from heapq import merge
from itertools import count, islice
from math import exp, log

import numpy as np

from ..model import Estimate, Model, Observation, PMBParameters
from ..util.assignment import assignment_costs, ranked_assignments
from ..util.bernoulli import Alternatives, Bernoulli, alternatives, new_targets, undetected
from ..util.gaussian import measurements, motion
from ..util.mixture import Component, births, propagate


@dataclass(frozen=True)
class Hypothesis:
    """One consistent history of joint associations and its normalized probability."""

    weight: float
    tracks: tuple[Bernoulli, ...]


class PMBM:
    """Keep distinct explanations of ambiguous associations across scans.

    Each global hypothesis selects one local Bernoulli per included track.
    Hypotheses share unchanged local states. With max_hypotheses=1, only the
    best assignment survives each step (the project's GNN-PMB variant).
    """

    def __init__(
        self,
        model: Model = Model(),
        *,
        params: PMBParameters = PMBParameters(),
        max_hypotheses: int = 50,
        hypothesis_threshold: float = 1e-4,
    ):
        if (
            type(max_hypotheses) is not int
            or max_hypotheses < 1
            or not 0 <= hypothesis_threshold < 1
        ):
            raise ValueError("Check the global hypothesis limit and pruning threshold")
        self.model = model
        self.params = params
        self.max_hypotheses = max_hypotheses
        self.hypothesis_threshold = hypothesis_threshold
        self.poisson: list[Component] = []
        self.hypotheses = [Hypothesis(1.0, ())]
        self.ids = count(1)
        self.initial = True

    def step(self, detections: Sequence[Observation], dt: float = 1.0) -> list[Estimate]:
        """Run one scan and report the tracks in the most probable global hypothesis."""
        self.predict(detections, dt)
        self.update(detections)
        return self.extract_states()

    def predict(self, detections: Sequence[Observation], dt: float) -> None:
        """Propagate unseen targets and every distinct surviving local hypothesis."""
        transition, noise = motion(self.model, dt)
        survival = self.model.survival_probability
        newborn = births(self.model, detections, self.initial)
        self.poisson = propagate(self.poisson, survival, transition, noise) + newborn

        predicted = {}
        for parent in self.hypotheses:
            for track in parent.tracks:
                if track not in predicted:
                    predicted[track] = track.predict(survival, transition, noise)
        self.hypotheses = [
            Hypothesis(parent.weight, tuple(predicted[t] for t in parent.tracks))
            for parent in self.hypotheses
        ]
        self.initial = False

    def update(self, detections: Sequence[Observation]) -> None:
        """Build the local hypotheses once, then rank globally feasible combinations."""
        new_weights, newborn = new_targets(
            self.poisson, detections, self.model, self.params, self.ids
        )
        self.poisson = undetected(self.poisson, self.model, self.params)

        observations = measurements(detections, self.model)
        choices = {}
        for parent in self.hypotheses:
            for track in parent.tracks:
                if track not in choices:
                    choices[track] = alternatives(
                        track, detections, observations, self.model, self.params
                    )

        # Each generator yields decreasing log weights. A lazy merge gets the
        # global top K without requesting K solutions from every parent.
        branches = [
            self.children(parent, choices, new_weights, newborn) for parent in self.hypotheses
        ]
        ranked = merge(*branches, key=lambda child: child[0], reverse=True)
        self.hypotheses = self.prune(list(islice(ranked, self.max_hypotheses)))

    def children(
        self,
        parent: Hypothesis,
        choices: dict[Bernoulli, Alternatives],
        new_weights: np.ndarray,
        newborn: dict[int, Bernoulli],
    ) -> Iterator[tuple[float, tuple[Bernoulli, ...]]]:
        """Enumerate one parent's best assignments using Murty's algorithm.

        Start with all old tracks missed and every measurement new or clutter.
        Associating i to j replaces both factors with a single detection factor.
        The product of all new-or-clutter weights is common to every parent,
        so it cancels in normalization.
        """
        local = [choices[t] for t in parent.tracks]
        baseline = log(parent.weight) + sum(log(choice.miss_weight) for choice in local)
        # A track without gated observations is always missed. Leaving its row
        # out reduces the cost matrix and also handles scans with no detections.
        active = [i for i, choice in enumerate(local) if choice.detected]
        odds = np.empty((len(active), len(new_weights)))
        for row, i in enumerate(active):
            odds[row] = local[i].hit_weights / (local[i].miss_weight * new_weights)

        costs = assignment_costs(odds)
        for cost, columns in ranked_assignments(costs, self.max_hypotheses):
            tracks = [choice.missed for choice in local]
            used = set()
            for i, j in zip(active, columns, strict=True):
                if j < len(new_weights):
                    tracks[i] = local[i].detected[j]
                    used.add(j)
            tracks.extend(track for j, track in newborn.items() if j not in used)
            yield baseline - cost, tuple(tracks)

    def prune(self, ranked: list[tuple[float, tuple[Bernoulli, ...]]]) -> list[Hypothesis]:
        """Discard weak tracks, combine identical surviving histories and normalize."""
        # Subtracting the highest log weight avoids underflow on crowded scans.
        best = ranked[0][0]
        combined = {}
        for log_weight, tracks in ranked:
            retained = tuple(t for t in tracks if t.existence > self.params.existence_threshold)
            combined[retained] = combined.get(retained, 0.0) + exp(log_weight - best)

        ordered = sorted(combined.items(), key=lambda item: -item[1])
        cutoff = self.hypothesis_threshold * sum(combined.values())
        kept = [(tracks, w) for tracks, w in ordered if w > cutoff] or ordered[:1]
        total = sum(w for _, w in kept)
        return [Hypothesis(w / total, tracks) for tracks, w in kept]

    def extract_states(self) -> list[Estimate]:
        """Select the winning history, then threshold individual existence probabilities."""
        best = self.hypotheses[0]
        return [
            t.estimate() for t in best.tracks if t.existence > self.params.extraction_threshold
        ]
