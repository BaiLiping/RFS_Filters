"""Cardinalized PHD filter for linear Gaussian dynamics and Poisson clutter."""

from collections.abc import Sequence

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import binom, poisson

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


class GMCPHD:
    """Track both a Gaussian-mixture intensity and P(number of targets = n).

    The cardinality distribution links measurements that the PHD update treats
    separately. All count probabilities below are indexed from 0 to max_targets.
    """

    def __init__(
        self,
        model: Model = Model(),
        *,
        max_targets: int = 10,
        prune_threshold: float = 1e-5,
        merge_gate: float = 0.1,
        max_components: int = 30,
    ):
        limits = (max_targets, max_components)
        if not all(type(n) is int and n >= 1 for n in limits) or not (
            prune_threshold >= 0 and merge_gate >= 0
        ):
            raise ValueError("Check GM-CPHD thresholds, target and component limits")
        self.model = model
        self.counts = np.arange(max_targets + 1)
        self.cardinality = np.zeros(max_targets + 1)
        self.cardinality[0] = 1.0
        self.intensity: list[Component] = []
        self.initial = True
        self.prune_threshold = prune_threshold
        self.merge_gate = merge_gate
        self.max_components = max_components
        # Row i, column n is the chance that i of n targets survive.
        self.survival = binom.pmf(self.counts[:, None], self.counts, model.survival_probability)

    def step(self, detections: Sequence[Observation], dt: float = 1.0) -> list[Estimate]:
        """Predict and correct the count and intensity together, then reduce the mixture."""
        predicted, prior = self.predict(detections, dt)
        updated, self.cardinality = self.update(predicted, prior, detections)
        reduced = prune_and_merge(
            updated, self.prune_threshold, self.merge_gate, self.max_components
        )

        # Reduction loses mass. Match the retained intensity to E[N | Z] again.
        if not reduced and updated:
            reduced = [max(updated, key=lambda c: c.weight)]
        self.intensity = self.match_count(reduced, self.cardinality)
        self.initial = False
        return self.extract_states()

    def match_count(self, mixture: list[Component], cardinality: np.ndarray) -> list[Component]:
        """Rescale mixture mass after truncating the count distribution or pruning peaks."""
        mass = sum(c.weight for c in mixture)
        expected = float(cardinality @ self.counts)
        if mass == 0 or expected == 0:
            return []
        return [Component(expected * (c.weight / mass), c.state) for c in mixture]

    def predict(
        self, detections: Sequence[Observation], dt: float
    ) -> tuple[list[Component], np.ndarray]:
        """Convolve the binomial survivor count with the Poisson birth count."""
        transition, noise = motion(self.model, dt)
        surviving = propagate(
            self.intensity, self.model.survival_probability, transition, noise
        )
        newborn = births(self.model, detections, self.initial)
        birth_rate = sum(c.weight for c in newborn)
        survivors = self.survival @ self.cardinality
        # A common scale cancels after truncation. Subtract the largest retained
        # log probability so even a birth count far above the cap is well defined.
        log_birth = poisson.logpmf(self.counts, birth_rate)
        birth_count = np.exp(log_birth - log_birth.max())
        predicted = np.convolve(survivors, birth_count)[: len(self.counts)]
        predicted /= predicted.sum()
        return self.match_count(surviving + newborn, predicted), predicted

    def update(
        self, predicted: list[Component], prior: np.ndarray, detections: Sequence[Observation]
    ) -> tuple[list[Component], np.ndarray]:
        """Allocate posterior count between undetected targets and each measurement."""
        mass = sum(c.weight for c in predicted)
        if mass == 0:
            return [], prior
        projections, weights = measurement_table(predicted, detections, self.model)
        evidence = weights.sum(axis=0)
        # Compare the likelihood under a single target with uniform clutter.
        ratios = (evidence / mass) / self.model.clutter_density
        posterior, detected, missed_count = self.cardinality_update(prior, ratios)

        # Normalize before multiplying. With no births over many empty scans
        # both the predicted mass and the expected missed count can be tiny.
        missed = [Component(missed_count * (c.weight / mass), c.state) for c in predicted]
        # Split the marginal mass of measurement j among its possible source Gaussians.
        scales = np.divide(detected, evidence, out=np.zeros_like(evidence), where=evidence > 0)
        return missed + detected_components(
            projections, detections, weights * scales
        ), posterior

    def cardinality_update(
        self, prior: np.ndarray, ratios: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Sum over the unknown number j of target-generated measurements.

        For n targets, a particular subset of j detections contributes the product
        of its likelihood ratios times n!/(n-j)! and (1-p_D)^(n-j). A polynomial
        product sums over subsets without enumerating them. Log space keeps dense
        scans from overflowing.
        """
        degree = min(len(ratios), len(self.counts) - 1)
        n = self.counts[:, None]
        j = np.arange(degree + 1)
        with np.errstate(divide="ignore"):
            log_ratios = np.log(ratios)
            log_prior = np.log(prior)
        missed = np.log1p(-self.model.detection_probability)
        log_factor = log_prior[:, None] + gammaln(n + 1) - gammaln(n - j + 1) + (n - j) * missed
        log_factor[n < j] = -np.inf

        # prefix[i, j] is log e_j for the first i measurements (elementary
        # symmetric polynomial). Adding z_i either keeps or increases the degree.
        prefix = np.full((len(ratios) + 1, degree + 1), -np.inf)
        prefix[:, 0] = 0
        for i, ratio in enumerate(log_ratios):
            prefix[i + 1, 1:] = np.logaddexp(prefix[i, 1:], ratio + prefix[i, :-1])

        joint = log_factor + prefix[-1]
        normalizer = logsumexp(joint)
        probabilities = np.exp(joint - normalizer)
        posterior = probabilities.sum(axis=1)
        missed_count = float(np.sum(probabilities * (n - j)))

        # Going backwards, suffix[j] scores the remaining observations given
        # that j earlier ones were generated by targets. This avoids computing
        # a separate leave-one-out polynomial from scratch for each detection.
        suffix = logsumexp(log_factor, axis=0)
        detected = np.zeros(len(ratios))
        for i in range(len(ratios) - 1, -1, -1):
            take = log_ratios[i] + suffix[1:]
            detected[i] = np.exp(logsumexp(prefix[i, :-1] + take) - normalizer)
            suffix[:-1] = np.logaddexp(suffix[:-1], take)
        return posterior, detected, missed_count

    def extract_states(self) -> list[Estimate]:
        """Use the most likely count and the strongest distinct mixture peaks."""
        count = int(np.argmax(self.cardinality))
        return [
            Estimate(None, c.state.mean.copy(), c.weight, c.state.detection)
            for c in self.intensity[:count]
        ]
