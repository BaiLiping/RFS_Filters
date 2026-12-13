"""Public inputs, estimates and parameters shared by both tracking workflows."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Detection:
    """One position observation in metres. Velocity (m/s) initializes new tracks only."""

    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    score: float = 1.0

    def __post_init__(self):
        if not all(map(isfinite, (self.x, self.y, self.vx, self.vy))):
            raise ValueError("Detection positions and velocities must be finite")
        if not 0 <= self.score <= 1:
            raise ValueError("Detection score must be in [0, 1]")


@dataclass(frozen=True)
class Estimate:
    """One output state [x, y, vx, vy] and the observation carrying its box metadata.

    Intensity filters return unlabeled states (track_id is None). Their weight is a
    component mass. For a Bernoulli it is the existence probability.
    """

    track_id: int | None
    mean: np.ndarray
    weight: float
    detection: Detection | None


@dataclass(frozen=True)
class BirthModel:
    """Poisson birth intensity for the random finite set filters.

    In simulation, split the initial mass equally among broad Gaussian priors.
    Later scans use the first centre. Empty centres select the nuScenes heuristic
    of placing a narrow component at each detection, with rate per detection.
    """

    centers: tuple[tuple[float, float], ...] = ((100.0, 100.0),)
    velocity: tuple[float, float] = (0.0, 0.0)
    position_std: float = 150.0
    initial_rate: float = 4.0
    rate: float = 0.005

    def __post_init__(self):
        for point in (*self.centers, self.velocity):
            if len(point) != 2 or not all(map(isfinite, point)):
                raise ValueError("Birth centres and velocity must be finite pairs")
        if not 0 < self.position_std < np.inf:
            raise ValueError("Birth position_std must be positive and finite")
        if not all(0 <= rate < np.inf for rate in (self.initial_rate, self.rate)):
            raise ValueError("Birth rates must be nonnegative and finite")


@dataclass(frozen=True)
class Model:
    """Constant-velocity motion and position-only measurement model.

    The gate is a squared Mahalanobis distance. Clutter density is the expected
    number of false measurements per square metre per scan. Detection probability
    stays below one so a missed detection always has nonzero likelihood.
    """

    detection_probability: float = 0.9
    survival_probability: float = 0.99
    clutter_density: float = 10 / 90_000
    gate: float = 16.0
    measurement_variance: tuple[float, float] = (1.0, 1.0)
    acceleration_std: float = 0.1
    # Optional per-scan (qx, qy) variances override acceleration noise.
    process_variance: tuple[float, float] | None = None
    velocity_std: float = 1.0
    birth: BirthModel = BirthModel()

    def __post_init__(self):
        if not 0 <= self.detection_probability < 1:
            raise ValueError("detection_probability must be in [0, 1)")
        if not 0 <= self.survival_probability <= 1:
            raise ValueError("survival_probability must be in [0, 1]")
        if not self.gate > 0:
            raise ValueError("gate must be positive")
        if not 0 < self.clutter_density < np.inf:
            raise ValueError("clutter_density must be positive and finite")
        if not 0 <= self.acceleration_std < np.inf or not 0 < self.velocity_std < np.inf:
            raise ValueError("Check acceleration_std (>= 0) and velocity_std (> 0)")
        if len(self.measurement_variance) != 2 or not all(
            0 < v < np.inf for v in self.measurement_variance
        ):
            raise ValueError("measurement_variance must contain two positive variances")
        if self.process_variance is not None and (
            len(self.process_variance) != 2
            or not all(0 <= v < np.inf for v in self.process_variance)
        ):
            raise ValueError("process_variance must contain two nonnegative variances")


@dataclass(frozen=True)
class PMBParameters:
    """Shared pruning and reporting thresholds for PMB and PMBM."""

    poisson_threshold: float = 1e-4
    existence_threshold: float = 1e-5
    extraction_threshold: float = 0.4
    poisson_gate: float | None = None  # Default to the ordinary measurement gate.
    # Optional nuScenes heuristics, disabled for simulated point measurements.
    use_score_as_pd: bool = False
    confidence_threshold: float = 1.0

    def __post_init__(self):
        if not 0 <= self.poisson_threshold < np.inf:
            raise ValueError("Invalid Poisson pruning threshold")
        if not 0 <= self.existence_threshold <= self.extraction_threshold <= 1:
            raise ValueError("Expected 0 <= existence_threshold <= extraction_threshold <= 1")
        if self.poisson_gate is not None and not self.poisson_gate > 0:
            raise ValueError("poisson_gate must be positive")
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("Invalid confidence threshold")
