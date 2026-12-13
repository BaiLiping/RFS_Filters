"""Small nuScenes-format runs requiring no downloaded data or detector model."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from rfs_filters import FILTERS, Estimate
from rfs_filters.nuscenes.__main__ import main
from rfs_filters.nuscenes.boxes import read_box, suppress_duplicates
from rfs_filters.nuscenes.json_io import read_json, write_submission
from rfs_filters.nuscenes.scenes import Frame, Scene, load_index
from rfs_filters.nuscenes.settings import CLASSES, Settings, load_settings
from rfs_filters.nuscenes.tracking import Labeler, track

EXAMPLE = Path(__file__).parents[1] / "examples" / "nuscenes"


@pytest.fixture
def demo():
    scenes = load_index(EXAMPLE / "dataset_info.json", "demo")
    detections = json.loads((EXAMPLE / "detections.json").read_text())
    return scenes, detections


def test_demo_uses_elapsed_time_and_carries_box_through_a_miss(demo):
    scenes, detections = demo
    submission = track(scenes, detections)
    assert submission["meta"] == detections["meta"]
    frames = submission["results"]
    assert frames.keys() == detections["results"].keys()
    assert {boxes[0]["tracking_id"] for boxes in frames.values()} == {"street_car_1"}
    # Frame 2 has no observations. The car moves 0.8 m in the 0.4 second gap.
    (box,) = frames["frame-2"]
    np.testing.assert_allclose(box["translation"], [11.8, 5, 0.8])
    assert box["velocity"] == [2, 0]
    assert box["rotation"] == [1, 0, 0, 0]
    assert box["size"] == [1.8, 4.2, 1.6]
    assert box["tracking_score"] == 0.96
    assert box["tracking_name"] == "car"


@pytest.mark.parametrize("name", FILTERS)
def test_submission_keeps_every_frame_and_unique_track_ids(demo, name):
    scenes, detections = demo
    # Add a second class alongside four consistently observed car boxes.
    for i, (token, boxes) in enumerate(detections["results"].items()):
        car = dict(detections["results"]["frame-0"][0], sample_token=token)
        car["translation"] = [10 + i, 5, 0.8]
        pedestrian = dict(
            car, detection_name="pedestrian", translation=[45, 80, 1], velocity=[0, 0]
        )
        boxes[:] = [car, pedestrian, dict(car, detection_name="barrier")]
    output = track(scenes, detections, name)
    json.dumps(output, allow_nan=False)
    assert len(output["results"]) == 4
    observed = set()
    for token, boxes in output["results"].items():
        assert len({b["tracking_id"] for b in boxes}) == len(boxes)
        for box in boxes:
            assert box["sample_token"] == token
            observed.add(box["tracking_name"])
    assert observed == {"car", "pedestrian"}


def test_extra_detector_tokens_are_ignored_and_scene_state_is_reset(demo):
    _, detections = demo
    first = Scene("a", (Frame("frame-0", 0),))
    second = Scene("b", (Frame("frame-2", 10), Frame("frame-3", 20)))
    output = track([first, second], detections)["results"]
    assert "frame-1" not in output
    assert output["frame-2"] == []
    assert output["frame-0"][0]["tracking_id"] != output["frame-3"][0]["tracking_id"]


def test_missing_frame_is_distinct_from_an_empty_frame(demo):
    scenes, detections = demo
    del detections["results"]["frame-2"]
    with pytest.raises(ValueError, match="frame-2"):
        track(scenes, detections)


@pytest.mark.parametrize(
    "field, value",
    [
        ("translation", [1, 2]),
        ("rotation", [0, 0, 0, 0]),
        ("size", [1, 0, 2]),
        ("sample_token", "different"),
        ("detection_score", 1.2),
        ("velocity", [0, float("nan")]),
    ],
)
def test_invalid_box_is_rejected(demo, field, value):
    scenes, detections = demo
    detections["results"]["frame-0"][0][field] = value
    with pytest.raises(ValueError):
        track(scenes, detections)


def test_class_and_detector_score_selection(demo):
    scenes, detections = demo
    settings = load_settings(min_score=0.99)
    assert all(
        not frame for frame in track(scenes, detections, settings=settings)["results"].values()
    )
    assert all(
        not frame for frame in track(scenes, detections, classes=["bus"])["results"].values()
    )


def test_unknown_detection_name_is_distinct_from_nontracking_classes(demo):
    scenes, detections = demo
    car = detections["results"]["frame-0"][0]
    detections["results"]["frame-0"] = [
        dict(car, detection_name=name)
        for name in ("traffic_cone", "barrier", "construction_vehicle")
    ]
    assert track(scenes, detections)["results"]["frame-0"] == []
    car["detection_name"] = "vehicle.car"
    detections["results"]["frame-0"].append(car)
    with pytest.raises(ValueError, match="vehicle.car.*frame-0"):
        track(scenes, detections)


def test_pmb_iteration_limit_reports_class_and_sample(demo, monkeypatch, caplog):
    tracker = Settings().tracker("pmb")
    tracker.max_iterations = 1
    monkeypatch.setattr(Settings, "tracker", lambda self, name: tracker)
    result = track(*demo, filter_name="pmb", classes=["car"])
    assert "car at sample frame-1" in caplog.text
    assert "approximate marginals" in caplog.text
    assert result["results"]["frame-1"]


def test_unlabeled_states_use_velocity_and_one_to_one_links():
    def state(x, vx=0):
        return Estimate(None, np.array([x, 0, vx, 0]), 1.0, None)

    linker = Labeler()
    assert linker.label([state(0, 6), state(5, -6)], dt=0.5) == [1, 2]
    assert linker.label([state(2), state(3), state(12)], dt=0.5) == [2, 1, 3]
    assert linker.label([], dt=0.5) == []
    assert linker.label([state(2)], dt=0.5) == [4]


def test_nms_accounts_for_elevation_and_yaw(demo):
    pytest.importorskip("shapely")
    _, detections = demo
    first = detections["results"]["frame-0"][0]
    boxes = [
        read_box(dict(first, detection_score=0.4), "frame-0"),
        read_box(first, "frame-0"),
        read_box(dict(first, rotation=[2**-0.5, 0, 0, 2**-0.5]), "frame-0"),
        read_box(dict(first, translation=[10, 5, 3]), "frame-0"),
    ]
    assert suppress_duplicates(boxes, 0.5) == boxes[1:]
    # A threshold of 1 keeps even identical boxes, despite floating-point roundoff.
    assert suppress_duplicates(boxes[:2], 1.0) == [boxes[1], boxes[0]]


def test_json_settings_precedence(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"default":{"gate":7}, "car":{"gate":12,"min_score":0.65}}')
    settings = load_settings(path, min_score=0.35)
    assert set(settings) == set(CLASSES)
    assert settings["car"].gate == 12
    assert settings["truck"].gate == 7
    assert settings["car"].min_score == 0.35
    path.write_text('{"car":{"gate_typo":2}}')
    with pytest.raises(ValueError, match="gate_typo"):
        load_settings(path)


def test_duplicate_settings_group_is_rejected(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"car": {"gate": 5}, "car": {"min_score": 0.2}}')
    with pytest.raises(ValueError, match="Duplicate key 'car'"):
        load_settings(path)


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity"])
def test_nonstandard_json_numbers_are_rejected(tmp_path, number):
    path = tmp_path / "boxes.json"
    path.write_text(f"[{number}]")
    with pytest.raises(ValueError, match="boxes.json.*Invalid JSON number"):
        read_json(path)


def test_duplicate_detector_token_preserves_previous_output(monkeypatch, tmp_path, capsys):
    detections = tmp_path / "detections.json"
    data = (EXAMPLE / "detections.json").read_text()
    detections.write_text(data.replace('"frame-0":', '"frame-0": [], "frame-0":'))
    output = tmp_path / "submission.json"
    output.write_text("previous result")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rfs-nuscenes",
            "--index",
            str(EXAMPLE / "dataset_info.json"),
            "--split",
            "demo",
            "--detections",
            str(detections),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "Duplicate key 'frame-0'" in capsys.readouterr().err
    assert output.read_text() == "previous result"


@pytest.mark.parametrize("table", ["scene.json", "sample_annotation.json"])
def test_cli_protects_dataset_tables(monkeypatch, tmp_path, capsys, table):
    output = tmp_path / "v1.0-mini" / table
    output.parent.mkdir()
    output.write_text("original table")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rfs-nuscenes",
            "--dataroot",
            str(tmp_path),
            "--detections",
            str(EXAMPLE / "detections.json"),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "dataset tables" in capsys.readouterr().err
    assert output.read_text() == "original table"


def test_demo_cli_and_failed_write_protect_existing_results(monkeypatch, tmp_path):
    output = tmp_path / "results" / "submission.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rfs-nuscenes",
            "--index",
            str(EXAMPLE / "dataset_info.json"),
            "--split",
            "demo",
            "--detections",
            str(EXAMPLE / "detections.json"),
            "--output",
            str(output),
        ],
    )
    main()
    previous = output.read_bytes()
    assert len(json.loads(previous)["results"]) == 4
    with pytest.raises(ValueError):
        write_submission(output, {"bad_score": float("nan")})
    assert output.read_bytes() == previous
