"""Public inputs, estimates and parameters shared by both tracking workflows."""

from dataclasses import dataclass, field
from math import cos, isfinite, pi, sqrt

import numpy as np


@dataclass(frozen=True)
class Detection:
    """A position in metres. Velocity (m/s) initializes new tracks only.

    Height and vertical velocity are keyword-only so the third positional
    argument still means vx. A 3D model requires a measured z on every hit.
    """

    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    score: float = 1.0
    z: float | None = field(default=None, kw_only=True)
    vz: float = field(default=0.0, kw_only=True)

    def __post_init__(self):
        if not all(map(isfinite, (self.x, self.y, self.vx, self.vy, self.vz))) or (
            self.z is not None and not isfinite(self.z)
        ):
            raise ValueError("Detection positions and velocities must be finite")
        if self.z is None and self.vz != 0:
            raise ValueError("A vertical velocity requires a z position")
        if not 0 <= self.score <= 1:
            raise ValueError("Detection score must be in [0, 1]")

    def position(self, dimensions: int) -> tuple[float, ...]:
        """Select the coordinates used by the measurement model."""
        if dimensions == 2:
            return self.x, self.y
        if self.z is None:
            raise ValueError("3D tracking requires z for every detection")
        return self.x, self.y, self.z

    def initial_state(self, dimensions: int) -> np.ndarray:
        """Return position followed by velocity in the same axis order."""
        velocity = (self.vx, self.vy, self.vz)[:dimensions]
        return np.array((*self.position(dimensions), *velocity), dtype=float)


@dataclass(frozen=True)
class RangeBearing:
    """Slant range in metres, sensor-relative azimuth and optional elevation in radians.

    Positive azimuth rotates from x toward y. Elevation is above horizontal.
    Initial velocity, when supplied, is Cartesian in the world frame.
    """

    range_m: float
    bearing: float
    elevation: float | None = None
    vx: float = field(default=0.0, kw_only=True)
    vy: float = field(default=0.0, kw_only=True)
    vz: float = field(default=0.0, kw_only=True)
    score: float = field(default=1.0, kw_only=True)

    def __post_init__(self):
        if not 0 < self.range_m < np.inf:
            raise ValueError("range_m must be positive and finite")
        if not all(map(isfinite, (self.bearing, self.vx, self.vy, self.vz))):
            raise ValueError("Bearing and velocities must be finite")
        if self.elevation is not None and not -pi / 2 < self.elevation < pi / 2:
            raise ValueError("Elevation must lie strictly between -pi/2 and pi/2")
        if self.range_m * cos(self.elevation or 0.0) <= 1e-10:
            raise ValueError("Range and elevation put the detection on the sensor axis")
        if self.elevation is None and self.vz != 0:
            raise ValueError("A vertical velocity requires elevation")
        if not 0 <= self.score <= 1:
            raise ValueError("Detection score must be in [0, 1]")

    @property
    def coordinates(self) -> tuple[float, ...]:
        if self.elevation is None:
            return self.range_m, self.bearing
        return self.range_m, self.bearing, self.elevation


Observation = Detection | RangeBearing


@dataclass(frozen=True)
class Estimate:
    """One output state [position, velocity] and observation metadata.

    Intensity filters return unlabeled states (track_id is None). Their weight is a
    component mass. For a Bernoulli it is the existence probability.
    """

    track_id: int | None
    mean: np.ndarray
    weight: float
    detection: Observation | None


@dataclass(frozen=True)
class BirthModel:
    """Poisson birth intensity for the random finite set filters.

    In simulation, split the initial mass equally among broad Gaussian priors.
    Later scans use the first centre. Empty centres select the nuScenes heuristic
    of placing a narrow component at each detection, with rate per detection.
    """

    centers: tuple[tuple[float, ...], ...] = ((100.0, 100.0),)
    velocity: tuple[float, ...] | None = None
    position_std: float = 150.0
    initial_rate: float = 4.0
    rate: float = 0.005

    def __post_init__(self):
        if self.velocity is None:
            dimensions = len(self.centers[0]) if self.centers else 2
            object.__setattr__(self, "velocity", (0.0,) * dimensions)
        for point in (*self.centers, self.velocity):
            if (
                len(point) not in (2, 3)
                or len(point) != len(self.velocity)
                or not all(map(isfinite, point))
            ):
                raise ValueError(
                    "Birth centres and velocity must be matching finite pairs or triples"
                )
        if not 0 < self.position_std < np.inf:
            raise ValueError("Birth position_std must be positive and finite")
        if not all(0 <= rate < np.inf for rate in (self.initial_rate, self.rate)):
            raise ValueError("Birth rates must be nonnegative and finite")


@dataclass(frozen=True)
class Model:
    """Cartesian motion with Cartesian or nonlinear range-bearing measurements.

    The gate is a squared Mahalanobis distance. Clutter density is the expected
    number of false hits per unit measurement volume per scan. Detection probability
    stays below one so a missed detection always has nonzero likelihood.
    """

    detection_probability: float = 0.9
    survival_probability: float = 0.99
    clutter_density: float | None = None
    gate: float = 16.0
    measurement_variance: tuple[float, ...] | None = None
    acceleration_std: float = 0.1
    # Optional per-axis variances override acceleration noise.
    process_variance: tuple[float, ...] | None = None
    velocity_std: float = 1.0
    birth: BirthModel | None = None
    dimensions: int = 2
    measurement_model: str = "cartesian"
    sensor_position: tuple[float, ...] | None = None
    sensor_yaw: float = 0.0

    def __post_init__(self):
        d = self.dimensions
        if type(d) is not int or d not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        if self.measurement_model not in ("cartesian", "range-bearing"):
            raise ValueError("measurement_model must be 'cartesian' or 'range-bearing'")
        polar = self.measurement_model == "range-bearing"
        if self.sensor_position is None:
            object.__setattr__(self, "sensor_position", (0.0,) * d)
        if len(self.sensor_position) != d or not all(map(isfinite, self.sensor_position)):
            raise ValueError("sensor_position must have one finite coordinate per axis")
        if not isfinite(self.sensor_yaw):
            raise ValueError("sensor_yaw must be finite")
        if not polar and (any(self.sensor_position) or self.sensor_yaw):
            raise ValueError("A sensor pose applies only to range-bearing measurements")
        if self.clutter_density is None:
            volume = 300 * sqrt(d) * 2 * pi ** (d - 1) if polar else 300**d
            object.__setattr__(self, "clutter_density", 10 / volume)
        if self.measurement_variance is None:
            # One metre and, for angular channels, one degree standard deviation.
            variance = (1.0,) + ((pi / 180) ** 2,) * (d - 1) if polar else (1.0,) * d
            object.__setattr__(self, "measurement_variance", variance)
        if self.birth is None:
            object.__setattr__(self, "birth", BirthModel(centers=((100.0,) * d,)))
        if self.birth.centers and len(self.birth.centers[0]) != d:
            raise ValueError("Birth centres must match the model dimensions")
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
        if len(self.measurement_variance) != d or not all(
            0 < v < np.inf for v in self.measurement_variance
        ):
            raise ValueError(f"measurement_variance must contain {d} positive variances")
        if self.process_variance is not None and (
            len(self.process_variance) != d
            or not all(0 <= v < np.inf for v in self.process_variance)
        ):
            raise ValueError(f"process_variance must contain {d} nonnegative variances")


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
