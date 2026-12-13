"""Read the nuScenes timeline without loading sensor data or annotations."""

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from .json_io import read_json

_SPLITS = {
    "v1.0-mini": ("mini_train", "mini_val"),
    "v1.0-trainval": ("train", "val"),
    "v1.0-test": ("test",),
}


@dataclass(frozen=True)
class Frame:
    """One sample key and its original integer timestamp in microseconds."""

    token: str
    timestamp: int

    def __post_init__(self) -> None:
        if not isinstance(self.token, str) or not self.token.strip():
            raise ValueError("Expected a nonempty sample token")
        if type(self.timestamp) is not int or self.timestamp < 0:
            raise ValueError(f"Expected a timestamp in integer microseconds for {self.token!r}")


@dataclass(frozen=True)
class Scene:
    """An independent sequence of samples. Reset the tracker at each scene boundary."""

    token: str
    frames: tuple[Frame, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.token, str) or not self.token.strip():
            raise ValueError("Expected a nonempty scene token")
        if not self.frames:
            raise ValueError(f"Scene {self.token!r} has no samples")
        if any(a.timestamp >= b.timestamp for a, b in pairwise(self.frames)):
            raise ValueError(f"Timestamps must increase strictly in scene {self.token!r}")


def _table(path: Path, field: str) -> dict[str, dict]:
    """Index a nuScenes table by token, rejecting ambiguous references."""
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in {path.name}")
    records = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Expected a record in {path.name}")
        for key in ("token", field):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Missing or invalid {key} in {path.name}")
        token = row["token"]
        if token in records:
            raise ValueError(f"Duplicate token {token!r} in {path.name}")
        records[token] = row
    return records


def load_scenes(dataroot: Path, version: str, split: str) -> list[Scene]:
    """Read official scene and sample tables, returning the requested split in token order."""
    if split not in _SPLITS.get(version, ()):
        raise ValueError(f"Unsupported nuScenes version {version!r} and split {split!r}")

    # Only the official split definitions need the devkit. Constructing a
    # NuScenes instance would also open maps and unrelated database tables.
    try:
        from nuscenes.utils.splits import create_splits_scenes
    except ImportError as exc:
        raise ImportError("Install the nuScenes extra with pip install '.[nuscenes]'") from exc

    directory = Path(dataroot) / version
    names = set(create_splits_scenes()[split])
    scenes = _table(directory / "scene.json", "name")
    selected = {token: row for token, row in scenes.items() if row["name"] in names}
    missing = names - {row["name"] for row in selected.values()}
    if missing:
        raise ValueError(f"Missing scene {min(missing)!r} from split {split!r}")
    if not selected or len(selected) != len(names):
        raise ValueError(f"Empty split or duplicate scene names for {split!r}")

    samples = _table(directory / "sample.json", "scene_token")
    result = [_follow_links(selected[token], samples) for token in sorted(selected)]
    if any(row["scene_token"] in selected for row in samples.values()):
        raise ValueError(f"Unlinked samples in split {split!r}")
    return result


def _follow_links(scene: dict, samples: dict[str, dict]) -> Scene:
    """Consume one scene in chronological order even if the table rows are shuffled."""
    token = scene["token"]
    frames = []
    previous = ""
    current = scene.get("first_sample_token")
    while current != "":
        # Removing each visited sample also catches cycles and repeated links.
        sample = samples.pop(current, None) if isinstance(current, str) else None
        if sample is None or sample["scene_token"] != token:
            raise ValueError(f"Broken sample link {current!r} in scene {token!r}")
        if sample.get("prev") != previous:
            raise ValueError(f"Broken previous sample link for {current!r}")
        frames.append(Frame(current, sample.get("timestamp")))
        previous, current = current, sample.get("next")

    if scene.get("last_sample_token") != previous:
        raise ValueError(f"Inconsistent final sample in scene {token!r}")
    count = scene.get("nbr_samples")
    if type(count) is not int or count != len(frames):
        raise ValueError(f"Inconsistent sample count in scene {token!r}")
    return Scene(token, tuple(frames))


def load_index(path: Path, split: str) -> list[Scene]:
    """Read the original dataset_info.json format without the nuScenes devkit."""
    index = read_json(path)
    if not isinstance(index, dict) or not isinstance(index.get(split), dict):
        raise ValueError(f"Missing split {split!r} in scene index")

    # The legacy format stores parallel arrays keyed by scene token. An
    # unmatched entry would shift all subsequent frame intervals.
    tokens = index[split].get("ordered_frame_info")
    times = index[split].get("time_stamp_info")
    if (
        not isinstance(tokens, dict)
        or not isinstance(times, dict)
        or not tokens
        or tokens.keys() != times.keys()
    ):
        raise ValueError("Expected matching scene keys for samples and timestamps")

    seen = set()
    scenes = []
    for scene, ids in sorted(tokens.items()):
        timestamps = times[scene]
        if (
            not isinstance(ids, list)
            or not isinstance(timestamps, list)
            or len(ids) != len(timestamps)
        ):
            raise ValueError(f"Expected paired sample and timestamp lists in scene {scene!r}")
        frames = []
        for token, timestamp in zip(ids, timestamps, strict=True):
            frame = Frame(token, timestamp)
            if token in seen:
                raise ValueError(f"Duplicate sample token {token!r} in scene index")
            seen.add(token)
            frames.append(frame)
        scenes.append(Scene(scene, tuple(frames)))
    return scenes
