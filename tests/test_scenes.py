"""Both nuScenes input formats describe the same ordered sequence of sample times."""

import json
import sys
from types import SimpleNamespace

import pytest

from rfs_filters.nuscenes.scenes import Frame, Scene, load_index, load_scenes


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def tables(tmp_path, monkeypatch):
    # The only optional dependency is the mapping from split to scene names.
    # No maps, sensor files or annotations are available to these tests.
    splits = {
        "mini_val": ["scene-2", "scene-1"],
        "mini_train": ["scene-3"],
        "val": ["scene-1"],
        "train": ["scene-2"],
        "test": ["scene-3"],
    }
    sdk = SimpleNamespace(create_splits_scenes=lambda: splits)
    monkeypatch.setitem(sys.modules, "nuscenes.utils.splits", sdk)
    scenes = [
        {
            "token": token,
            "name": name,
            "first_sample_token": first,
            "last_sample_token": last,
            "nbr_samples": count,
        }
        for token, name, first, last, count in [
            ("B", "scene-2", "b", "b", 1),
            ("C", "scene-3", "c", "c", 1),
            ("A", "scene-1", "a1", "a2", 2),
        ]
    ]
    samples = [
        {"token": "a2", "timestamp": 500_031, "scene_token": "A", "prev": "a1", "next": ""},
        {"token": "b", "timestamp": 17, "scene_token": "B", "prev": "", "next": ""},
        {"token": "c", "timestamp": 17, "scene_token": "C", "prev": "", "next": ""},
        {"token": "a1", "timestamp": 17, "scene_token": "A", "prev": "", "next": "a2"},
    ]

    def load(version="v1.0-mini", split="mini_val"):
        directory = tmp_path / version
        directory.mkdir(exist_ok=True)
        write_json(directory / "scene.json", scenes)
        write_json(directory / "sample.json", samples)
        return load_scenes(tmp_path, version, split)

    return scenes, samples, load


def test_index_and_shuffled_tables_agree(tables, tmp_path, monkeypatch):
    _, _, load = tables
    scenes = load()
    assert scenes == [
        Scene("A", (Frame("a1", 17), Frame("a2", 500_031))),
        Scene("B", (Frame("b", 17),)),
    ]

    monkeypatch.setitem(sys.modules, "nuscenes.utils.splits", None)
    index = {
        "ordered_frame_info": {"B": ["b"], "A": ["a1", "a2"]},
        "time_stamp_info": {"A": [17, 500_031], "B": [17]},
    }
    path = write_json(tmp_path / "dataset_info.json", {"mini_val": index})
    assert load_index(path, "mini_val") == scenes
    with pytest.raises(ImportError, match="pip install"):
        load()


@pytest.mark.parametrize(
    ("version", "split", "expected"),
    [
        ("v1.0-mini", "mini_train", "C"),
        ("v1.0-trainval", "train", "B"),
        ("v1.0-trainval", "val", "A"),
        ("v1.0-test", "test", "C"),
    ],
)
def test_select_exact_split(tables, version, split, expected):
    _, _, load = tables
    assert [scene.token for scene in load(version, split)] == [expected]


@pytest.mark.parametrize("version", ["v1.0-mini", "v1.0-test", "v2.0"])
def test_split_version_mismatch_rejected_before_sdk_import(tmp_path, version):
    with pytest.raises(ValueError, match="split"):
        load_scenes(tmp_path, version, "val")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"token": "a1"}, "Duplicate"),
        ({"next": "a1"}, "Broken sample link"),
        ({"next": "missing"}, "Broken sample link"),
        ({"prev": "c"}, "previous sample link"),
        ({"scene_token": "C"}, "Broken sample link"),
        ({"scene_token": ["A"]}, "invalid scene_token"),
        ({"timestamp": 17}, "increase"),
        ({"timestamp": 0}, "increase"),
        ({"timestamp": 0.5}, "microseconds"),
    ],
)
def test_broken_sample_chain(tables, changes, message):
    _, samples, load = tables
    samples[0].update(changes)
    with pytest.raises(ValueError, match=message):
        load()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"name": "unknown"}, "Missing scene"),
        ({"name": []}, "invalid name"),
        ({"token": "A"}, "Duplicate token"),
        ({"nbr_samples": 2}, "sample count"),
        ({"nbr_samples": True}, "sample count"),
        ({"last_sample_token": "a1"}, "final sample"),
    ],
)
def test_inconsistent_scene(tables, changes, message):
    scenes, _, load = tables
    scenes[0].update(changes)
    with pytest.raises(ValueError, match=message):
        load()


def test_unlinked_sample(tables):
    _, samples, load = tables
    samples.append({"token": "orphan", "scene_token": "B"})
    with pytest.raises(ValueError, match="Unlinked"):
        load()


@pytest.mark.parametrize(
    ("tokens", "times"),
    [
        ({}, {}),
        ({"A": ["a"]}, {"B": [99]}),
        ({"A": []}, {"A": []}),
        ({"A": ["a"]}, {"A": [1, 2]}),
        ({"A": ["a", "a"]}, {"A": [1, 2]}),
        ({"A": ["a"], "B": ["a"]}, {"A": [1], "B": [2]}),
        ({"A": ["a", "b"]}, {"A": [2, 1]}),
        ({"A": ["a"]}, {"A": [True]}),
        ({"A": [""]}, {"A": [1]}),
        ({"A": "a"}, {"A": [1]}),
    ],
)
def test_malformed_index(tmp_path, tokens, times):
    index = {"ordered_frame_info": tokens, "time_stamp_info": times}
    path = write_json(tmp_path / "index.json", {"mini_val": index})
    with pytest.raises(ValueError):
        load_index(path, "mini_val")


def test_missing_or_duplicate_index_key(tmp_path):
    path = write_json(tmp_path / "index.json", {"mini_val": {}})
    with pytest.raises(ValueError, match="Missing split"):
        load_index(path, "test")
    path.write_text('{"val": {"ordered_frame_info": {"A": [], "A": []}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate key"):
        load_index(path, "val")
