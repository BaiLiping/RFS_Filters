"""Read nuScenes inputs and safely replace completed tracking submissions."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NoReturn


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    # A repeated sample token would otherwise silently erase its earlier detections.
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"Duplicate key {key!r}")
        record[key] = value
    return record


def _reject_constant(value: str) -> NoReturn:
    raise ValueError(f"Invalid JSON number {value}")


def read_json(path: Path) -> dict | list:
    """Load a table, index, config or detector file with unambiguous JSON keys."""
    try:
        with Path(path).open(encoding="utf-8") as file:
            data = json.load(
                file, object_pairs_hook=_unique_keys, parse_constant=_reject_constant
            )
        if not isinstance(data, (dict, list)):
            raise ValueError("Expected a JSON object or array")
        return data
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def write_submission(path: Path, submission: dict) -> None:
    """Replace a previous result only after the new JSON has been written successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False)
    try:
        with temporary:
            json.dump(submission, temporary, allow_nan=False)
            temporary.write("\n")
        Path(temporary.name).replace(path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
