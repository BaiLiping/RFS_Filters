"""Run independent per-class trackers on a nuScenes detection submission."""

import logging
from collections.abc import Sequence
from itertools import count

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from rfs_filters.filters import canonical_name
from rfs_filters.model import Estimate

from .boxes import Box, read_box, suppress_duplicates, tracking_record
from .scenes import Scene
from .settings import CLASSES, Settings, load_settings

_META_KEYS = ("use_camera", "use_lidar", "use_radar", "use_map", "use_external")
# The detector taxonomy includes three classes outside the tracking task.
_DETECTION_NAMES = {*CLASSES, "barrier", "traffic_cone", "construction_vehicle"}


class Labeler:
    """Assign output IDs to unlabeled GM-PHD and GM-CPHD states.

    Predict the previous reported positions for one interval. Link at most one
    new estimate per prediction within 2 m. This reporting step never feeds
    back into the intensity recursion. A gap starts a new ID.
    """

    def __init__(self):
        self.previous: dict[int, np.ndarray] = {}
        self.ids = count(1)

    def label(self, estimates: list[Estimate], dt: float) -> list[int]:
        labels = {}
        if self.previous and estimates:
            ids = list(self.previous)
            d = len(estimates[0].mean) // 2
            predicted = [x[:d] + dt * x[d:] for x in self.previous.values()]
            distances = cdist(predicted, [e.mean[:d] for e in estimates])
            rows, columns = linear_sum_assignment(np.minimum(distances, 2.0))
            for i, j in zip(rows, columns, strict=True):
                if distances[i, j] < 2.0:
                    labels[j] = ids[i]

        result = [labels[j] if j in labels else next(self.ids) for j in range(len(estimates))]
        self.previous = {label: e.mean for label, e in zip(result, estimates, strict=True)}
        return result


def group_detections(
    token: str, records: list[dict], settings: dict[str, Settings]
) -> dict[str, list[Box]]:
    """Select the requested tracking classes and apply score thresholds and optional NMS."""
    if not isinstance(records, list):
        raise ValueError(f"Expected a list of detections for {token}")
    grouped = {name: [] for name in settings}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("detection_name"), str):
            raise ValueError(
                f"Expected nuScenes detector boxes with detection_name for {token}"
            )
        name = record["detection_name"]
        if name not in _DETECTION_NAMES:
            raise ValueError(f"Unknown detection_name {name!r} for sample {token!r}")
        if name not in grouped:
            continue
        box = read_box(record, token)
        if box.score >= settings[name].min_score:
            grouped[name].append(box)
    for name, boxes in grouped.items():
        threshold = settings[name].nms_iou
        if threshold is not None:
            grouped[name] = suppress_duplicates(boxes, threshold)
    return grouped


def track(
    scenes: Sequence[Scene],
    detections: dict,
    filter_name: str = "gnn-pmb",
    *,
    settings: dict[str, Settings] | None = None,
    classes: Sequence[str] = CLASSES,
) -> dict:
    """Return a nuScenes tracking submission for exactly the samples in scenes.

    A detector file may span a larger split, e.g. all of val for a mini_val run.
    An empty detection list is a valid missed scan. Missing sample keys indicate
    an incomplete detector file and are reported before tracking starts.
    """
    filter_name = canonical_name(filter_name)
    if not classes or not set(classes) <= set(CLASSES):
        raise ValueError("Select at least one valid nuScenes tracking class")
    if not isinstance(detections, dict) or not isinstance(detections.get("results"), dict):
        raise ValueError("Expected a nuScenes detection submission with a results dictionary")
    meta = detections.get("meta")
    if not isinstance(meta, dict) or not all(isinstance(meta.get(k), bool) for k in _META_KEYS):
        raise ValueError(f"Expected a meta object with boolean flags {', '.join(_META_KEYS)}")
    records = detections["results"]
    for scene in scenes:
        for frame in scene.frames:
            if frame.token not in records:
                raise ValueError(
                    f"No detections entry for sample {frame.token}. Use [] for an empty scan."
                )

    if settings is None:
        settings = load_settings()
    selected = {name: settings[name] for name in classes}
    results = {}
    for scene in scenes:
        # Never carry posterior state or track labels across independent scenes.
        trackers = {name: config.tracker(filter_name) for name, config in selected.items()}
        labelers = {name: Labeler() for name in selected}
        previous = None
        for frame in scene.frames:
            # On the first scan there is no previous state to propagate.
            dt = 0.5 if previous is None else (frame.timestamp - previous) / 1_000_000
            previous = frame.timestamp
            grouped = group_detections(frame.token, records[frame.token], selected)
            output = []
            for name, tracker in trackers.items():
                estimates = tracker.step(grouped[name], dt)
                if filter_name == "pmb" and not tracker.converged:
                    logging.getLogger(__name__).warning(
                        "PMB reached the iteration limit for %s at sample %s and returned "
                        "approximate marginals",
                        name,
                        frame.token,
                    )
                if filter_name in ("gm-phd", "gm-cphd"):
                    labels = labelers[name].label(estimates, dt)
                else:
                    labels = [estimate.track_id for estimate in estimates]
                for label, estimate in zip(labels, estimates, strict=True):
                    track_id = f"{scene.token}_{name}_{label}"
                    output.append(tracking_record(frame.token, name, track_id, estimate))

            # The devkit allows at most 500 boxes per sample across all classes.
            results[frame.token] = sorted(output, key=lambda b: -b["tracking_score"])[:500]
    return {"meta": {k: meta[k] for k in _META_KEYS}, "results": results}
