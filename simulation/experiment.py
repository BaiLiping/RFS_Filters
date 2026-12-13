"""Paired Monte Carlo trials. Each filter sees the same measurements in a trial."""

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from math import inf
from pathlib import Path

import numpy as np

from rfs_filters.filters import canonical_name, make_filter
from rfs_filters.model import BirthModel, Detection, Model, RangeBearing
from rfs_filters.util.gospa import GOSPA, calculate_gospa

from .scenarios import Scan, generate_scenario


@dataclass
class Trial:
    """Frame-aligned data, state estimates and metric values for one random seed."""

    seed: int
    frames: list[Scan]
    estimates: dict[str, list[np.ndarray]]
    scores: dict[str, list[GOSPA]]
    bp_converged: list[bool]  # One flag per scan when running PMB, otherwise empty.
    measurement_model: str = "cartesian"


def simulation_filter(
    name: str,
    clutter_rate: float = 10.0,
    dimensions: int = 2,
    measurement_model: str = "cartesian",
):
    """Build broad birth priors over a 300 m square or cube."""
    name = canonical_name(name)
    # A clutter-free experiment still needs a nonzero likelihood for the
    # clutter alternative in the association and cardinality calculations.
    volume = 300**dimensions
    if measurement_model == "range-bearing":
        volume = 300 * np.sqrt(dimensions) * 2 * np.pi ** (dimensions - 1)
    density = max(clutter_rate, 1e-9) / volume
    center = (100.0,) * dimensions
    gate = inf
    if name == "gm-phd":
        centers = tuple((100 + 50 * i, 100 - 50 * i, 100)[:dimensions] for i in range(4))
        birth = BirthModel(centers=centers, initial_rate=1.0)
    elif name == "gm-cphd":
        birth = BirthModel(centers=(center,), initial_rate=3.0)
    elif name == "pmb":
        # The old PMB demo adds four coincident components of mass 0.005.
        birth = BirthModel(centers=((0,) * dimensions,), initial_rate=1.0, rate=0.02)
    elif name in ("pmbm", "gnn-pmb"):
        birth = BirthModel(centers=(center,), velocity=(1.0,) * dimensions)
        gate = 20.0
    else:
        birth = None
        gate = 4.0
    model = Model(
        dimensions=dimensions,
        birth=birth,
        clutter_density=density,
        gate=gate,
        measurement_model=measurement_model,
    )
    if dimensions == 3 and name == "pmb":
        # Lower clutter per unit volume can slow BP at the four-way crossing.
        return make_filter(name, model=model, max_iterations=10_000)
    options = {"max_hypotheses": 200} if name == "pmbm" else {}
    return make_filter(name, model=model, **options)


def run_trial(
    filters: Sequence[str],
    *,
    scenario: str = "crossing",
    scans: int = 101,
    seed: int = 0,
    clutter_rate: float = 10.0,
    dimensions: int = 2,
    measurement_model: str = "cartesian",
) -> Trial:
    """Generate one scan sequence and run fresh trackers without exposing the truth."""
    if not filters:
        raise ValueError("Select at least one filter")
    frames = generate_scenario(
        scenario,
        scans,
        seed,
        clutter_rate=clutter_rate,
        dimensions=dimensions,
        measurement_model=measurement_model,
    )
    trackers = {
        canonical_name(name): simulation_filter(
            name, clutter_rate, dimensions, measurement_model
        )
        for name in filters
    }
    estimates = {name: [] for name in trackers}
    scores = {name: [] for name in trackers}
    bp_converged = []
    for frame in frames:
        detections = [
            RangeBearing(*row)
            if measurement_model == "range-bearing"
            else Detection(row[0], row[1], z=row[2] if dimensions == 3 else None)
            for row in frame.measurements
        ]
        for name, tracker in trackers.items():
            output = tracker.step(detections, dt=1.0)
            if name == "pmb":
                bp_converged.append(tracker.converged)
            states = np.array([estimate.mean for estimate in output]).reshape(
                -1, 2 * dimensions
            )
            estimates[name].append(states)
            scores[name].append(calculate_gospa(frame.truth, states, dimensions=dimensions))
    return Trial(seed, frames, estimates, scores, bp_converged, measurement_model)


def mean_distances(trials: Sequence[Trial], name: str) -> np.ndarray:
    """Average GOSPA distances across trials for each scan."""
    return np.mean(
        [[score.distance for score in trial.scores[name]] for trial in trials], axis=0
    )


def write_metrics(
    path: Path, trials: Sequence[Trial], scenario: str, clutter_rate: float
) -> None:
    """Store the unaveraged scores. Every row can be traced to its seed and scan."""
    # Preserve the original CSV schema for planar experiments.
    dimensions = trials[0].frames[0].measurements.shape[1]
    additional = {}
    if dimensions == 3 or trials[0].measurement_model != "cartesian":
        additional["dimensions"] = dimensions
    if trials[0].measurement_model != "cartesian":
        additional["measurement_model"] = trials[0].measurement_model
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "scenario",
                "clutter_rate",
                "seed",
                "scan",
                "filter",
                "targets",
                "measurements",
                "estimates",
                "gospa",
                "localization_sq",
                "missed_sq",
                "false_sq",
                "bp_converged",
                *additional.keys(),
            ]
        )
        for trial in trials:
            for name, scores in trial.scores.items():
                for i, score in enumerate(scores):
                    frame = trial.frames[i]
                    writer.writerow(
                        [
                            scenario,
                            clutter_rate,
                            trial.seed,
                            i,
                            name,
                            len(frame.truth),
                            len(frame.measurements),
                            len(trial.estimates[name][i]),
                            score.distance,
                            score.localization,
                            score.missed,
                            score.false,
                            trial.bp_converged[i] if name == "pmb" else None,
                            *additional.values(),
                        ]
                    )
