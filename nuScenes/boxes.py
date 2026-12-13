"""Conversion between nuScenes boxes and planar or spatial motion states."""

from dataclasses import dataclass, field
from math import atan2, cos, isclose, isfinite, prod, sin, sqrt

from rfs_filters.model import Detection, Estimate


@dataclass(frozen=True, kw_only=True)
class Box(Detection):
    """A detector box always carries height, including in planar tracking mode."""

    z: float = field()
    size: tuple[float, float, float]
    rotation: tuple[float, float, float, float]


def _vector(record: dict, key: str, length: int) -> tuple[float, ...]:
    values = record.get(key)
    if (
        not isinstance(values, list)
        or len(values) != length
        or not all(type(v) in (float, int) and isfinite(v) for v in values)
    ):
        raise ValueError(f"Expected {length} finite numbers in {key}")
    return tuple(values)


def read_box(record: dict, token: str) -> Box:
    """Validate a detector record and read position and velocity in the global frame."""
    if record.get("sample_token") != token:
        raise ValueError(f"Mismatched sample_token for {token}")
    x, y, z = _vector(record, "translation", 3)
    vx, vy = _vector(record, "velocity", 2)
    size = _vector(record, "size", 3)
    if min(size) <= 0:
        raise ValueError(f"Nonpositive box size for {token}")
    rotation = _vector(record, "rotation", 4)
    if not isclose(sqrt(sum(v * v for v in rotation)), 1.0, abs_tol=1e-3):
        raise ValueError(f"Expected a unit quaternion for {token}")
    score = record.get("detection_score")
    if type(score) not in (int, float):
        raise ValueError(f"Missing or invalid detection_score for {token}")
    return Box(x, y, vx, vy, score, z=z, size=size, rotation=rotation)


def tracking_record(token: str, name: str, track_id: str, estimate: Estimate) -> dict:
    """Write filtered position and planar velocity alongside the representative detector box.

    For a mixture, the strongest component supplies the box. A missed-detection
    component can carry an older observation into the current sample.
    """
    box = estimate.detection
    if not isinstance(box, Box):
        raise ValueError("A nuScenes estimate must have an associated detector box")
    if len(estimate.mean) == 6:
        x, y, z, vx, vy, _ = estimate.mean.tolist()
    else:
        x, y, vx, vy = estimate.mean.tolist()
        z = box.z
    return {
        "sample_token": token,
        "translation": [x, y, z],
        "size": list(box.size),
        "rotation": list(box.rotation),
        "velocity": [vx, vy],
        "tracking_id": track_id,
        "tracking_name": name,
        "tracking_score": box.score,
    }


def _footprint(box: Box):
    """Return a yaw-oriented rectangle, with local x along the box length."""
    try:
        from shapely.geometry import Polygon
    except ImportError as exc:
        raise ImportError(
            "For 3D NMS install the nuScenes extra with pip install '.[nuscenes]'"
        ) from exc

    w, x, y, z = box.rotation
    yaw = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    width, length, _ = box.size
    return Polygon(
        [
            (box.x + u * cos(yaw) - v * sin(yaw), box.y + u * sin(yaw) + v * cos(yaw))
            for u, v in [
                (length / 2, width / 2),
                (-length / 2, width / 2),
                (-length / 2, -width / 2),
                (length / 2, -width / 2),
            ]
        ]
    )


def suppress_duplicates(boxes: list[Box], threshold: float) -> list[Box]:
    """Greedy per-class 3D non-maximum suppression (NMS) using upright boxes."""
    kept = []
    for box in sorted(boxes, key=lambda b: -b.score):
        polygon = _footprint(box)
        top = box.z + box.size[2] / 2
        bottom = box.z - box.size[2] / 2
        for other, footprint in kept:
            overlap = min(top, other.z + other.size[2] / 2) - max(
                bottom, other.z - other.size[2] / 2
            )
            if overlap <= 0 or not polygon.intersects(footprint):
                continue
            intersection = polygon.intersection(footprint).area * overlap
            union = prod(box.size) + prod(other.size) - intersection
            # For identical boxes, roundoff at global coordinates can push IoU above 1.
            if min(1.0, intersection / union) > threshold:
                break
        else:
            kept.append((box, polygon))
    return [box for box, _ in kept]
