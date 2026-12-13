"""Gaussian mixture probability hypothesis density filter (Vo and Ma, 2006)."""

from collections.abc import Sequence

from ..model import Estimate, Model, Observation
from ..util.gaussian import motion
from ..util.mixture import (
    Component,
    births,
    detected_components,
    measurement_table,
    propagate,
    prune_and_merge,
)


class GMPHD:
    """Track the first moment of the target set as a Gaussian mixture.

    Integrating the intensity gives an expected count. There is no one-to-one
    assignment or persistent label in this recursion.
    """

    def __init__(
        self,
        model: Model = Model(),
        *,
        prune_threshold: float = 1e-4,
        merge_gate: float = 0.2,
        max_components: int = 100,
        extraction_threshold: float = 0.5,
    ):
        thresholds = (prune_threshold, merge_gate, extraction_threshold)
        if (
            not all(t >= 0 for t in thresholds)
            or type(max_components) is not int
            or max_components < 1
        ):
            raise ValueError("Check GM-PHD thresholds and component limit")
        self.model = model
        self.prune_threshold = prune_threshold
        self.merge_gate = merge_gate
        self.max_components = max_components
        self.extraction_threshold = extraction_threshold
        self.intensity: list[Component] = []
        self.initial = True

    def step(self, detections: Sequence[Observation], dt: float = 1.0) -> list[Estimate]:
        """Run one scan. Only the reduced mixture is carried to the next scan."""
        predicted = self.predict(detections, dt)
        updated = self.update(predicted, detections)
        self.intensity = prune_and_merge(
            updated, self.prune_threshold, self.merge_gate, self.max_components
        )
        self.initial = False
        return self.extract_states()

    def predict(self, detections: Sequence[Observation], dt: float) -> list[Component]:
        """Superpose the surviving intensity and the independent birth intensity."""
        transition, noise = motion(self.model, dt)
        survivors = propagate(
            self.intensity, self.model.survival_probability, transition, noise
        )
        return survivors + births(self.model, detections, self.initial)

    def update(
        self, predicted: list[Component], detections: Sequence[Observation]
    ) -> list[Component]:
        """Combine missed detections with one sub-mixture per observation."""
        missed = [
            Component((1 - self.model.detection_probability) * c.weight, c.state)
            for c in predicted
        ]
        projections, weights = measurement_table(predicted, detections, self.model)

        # Each column competes with clutter and all other explanations for z_j.
        # The column sum is the probability that a target generated that detection.
        weights /= self.model.clutter_density + weights.sum(axis=0)
        return missed + detected_components(projections, detections, weights)

    def extract_states(self) -> list[Estimate]:
        """A peak with mass near two can represent two unresolved targets."""
        return [
            Estimate(None, c.state.mean.copy(), c.weight, c.state.detection)
            for c in self.intensity
            if c.weight > self.extraction_threshold
            for _ in range(max(1, round(c.weight)))
        ]
