"""Reproducible starting parameters for global-frame nuScenes detections."""

from dataclasses import dataclass, fields, replace
from math import isfinite
from pathlib import Path

from rfs_filters.filters import canonical_name, make_filter
from rfs_filters.model import BirthModel, Model, PMBParameters

from .json_io import read_json

# Illustrative acceleration standard deviations (m/s²). Change these, and
# measurement_std in metres, to reflect the detector and scene being tested.
ACCELERATION = {
    "bicycle": 1.5,
    "bus": 1.5,
    "car": 2.0,
    "motorcycle": 2.5,
    "pedestrian": 1.0,
    "trailer": 1.0,
    "truck": 1.5,
}
CLASSES = tuple(ACCELERATION)


@dataclass(frozen=True)
class Settings:
    """One class's detector and tracker settings, overridable from a JSON file."""

    min_score: float = 0.2
    nms_iou: float | None = None
    measurement_std: float = 0.5
    acceleration_std: float = 2.0
    detection_probability: float = 0.9
    survival_probability: float = 0.99
    clutter_rate: float = 10.0
    gate: float = 12.0
    birth_rate: float = 0.006
    birth_position_std: float = 1.0
    extraction_threshold: float = 0.5
    confidence_threshold: float = 0.7
    use_score_as_pd: bool = False
    max_hypotheses: int = 50
    dimensions: int = 2
    clutter_height: float = 10.0

    def __post_init__(self):
        if type(self.dimensions) is not int or self.dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        if not 0 < self.clutter_height < float("inf"):
            raise ValueError("clutter_height must be positive and finite")
        if self.nms_iou is not None and not 0 <= self.nms_iou <= 1:
            raise ValueError("nms_iou must be in [0, 1] or null")
        if not 0 <= self.min_score <= 1 or not 0 <= self.confidence_threshold <= 1:
            raise ValueError("Score thresholds must be in [0, 1]")
        if not 0 < self.extraction_threshold <= 1 or not 0 < self.measurement_std < float(
            "inf"
        ):
            raise ValueError("Check extraction_threshold and measurement_std")
        if type(self.max_hypotheses) is not int or self.max_hypotheses < 1:
            raise ValueError("max_hypotheses must be a positive integer")
        if not isinstance(self.use_score_as_pd, bool):
            raise ValueError("use_score_as_pd must be a boolean")

    def tracker(self, name: str):
        """Construct a new tracker for a single scene and object class."""
        name = canonical_name(name)
        model = Model(
            dimensions=self.dimensions,
            measurement_variance=(self.measurement_std**2,) * self.dimensions,
            acceleration_std=self.acceleration_std,
            detection_probability=self.detection_probability,
            survival_probability=self.survival_probability,
            # Scale the planar surveillance area by the assumed vertical span in 3D.
            clutter_density=self.clutter_rate
            / (10_000 * (self.clutter_height if self.dimensions == 3 else 1)),
            gate=self.gate,
            birth=BirthModel(
                centers=(),
                initial_rate=self.birth_rate,
                rate=self.birth_rate,
                position_std=self.birth_position_std,
            ),
        )
        if name in ("pmb", "pmbm", "gnn-pmb"):
            params = PMBParameters(
                extraction_threshold=self.extraction_threshold,
                confidence_threshold=self.confidence_threshold,
                use_score_as_pd=self.use_score_as_pd,
                poisson_gate=4.0,
            )
            options = {"max_hypotheses": self.max_hypotheses} if name == "pmbm" else {}
            return make_filter(name, model=model, params=params, **options)
        if name == "gm-phd":
            return make_filter(
                name, model=model, extraction_threshold=self.extraction_threshold
            )
        if name == "gm-cphd":
            # The ten-target count cap used in simulation is too small for a street scene.
            return make_filter(name, model=model, max_targets=100, max_components=200)
        return make_filter(name, model=model)


def load_settings(
    path: Path | None = None,
    *,
    min_score: float | None = None,
    nms_iou: float | None = None,
    dimensions: int | None = None,
) -> dict[str, Settings]:
    """Apply shared settings, then class-specific settings, then explicit CLI overrides."""
    config = {} if path is None else read_json(path)
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON object with default and per-class settings")
    keys = {field.name for field in fields(Settings)}
    for group, values in config.items():
        if group not in (*CLASSES, "default") or not isinstance(values, dict):
            raise ValueError(f"Unknown or malformed settings group {group!r}")
        for key, value in values.items():
            if key not in keys:
                raise ValueError(f"Unknown setting {group}.{key}")
            if key == "use_score_as_pd" or (key == "nms_iou" and value is None):
                continue
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"Expected a finite number for {group}.{key}")

    overrides = {}
    if dimensions is not None:
        overrides["dimensions"] = dimensions
    if min_score is not None:
        overrides["min_score"] = min_score
    if nms_iou is not None:
        overrides["nms_iou"] = nms_iou
    settings = {}
    for name in CLASSES:
        base = Settings(acceleration_std=ACCELERATION[name])
        settings[name] = replace(
            base, **(config.get("default", {}) | config.get(name, {}) | overrides)
        )
    return settings
