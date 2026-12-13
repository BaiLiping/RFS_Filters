"""Check the two checkout entry points and the published nuScenes data."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from nuScenes.results.plot import render
from nuScenes.settings import CLASSES
from rfs_filters import FILTERS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "nuScenes" / "results"


@pytest.mark.parametrize(
    ("module", "command"), [("simulation", "rfs-simulate"), ("nuScenes", "rfs-nuscenes")]
)
def test_run_workflow_from_repo_root(module, command):
    proc = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    assert command in proc.stdout


def test_archived_figure_matches_the_seven_class_results():
    with (RESULTS / "val.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    by_class = {row["class"]: row for row in rows}
    total = by_class.pop("overall")
    assert set(by_class) == set(CLASSES)
    assert sum(int(row["IDS"]) for row in by_class.values()) == int(total["IDS"])
    for compact, filename in [(False, "val.svg"), (True, "val-compact.svg")]:
        assert render(rows, compact=compact) == (RESULTS / filename).read_text(encoding="utf-8")


def test_mini_results_cover_the_same_samples_for_every_filter():
    with (RESULTS / "mini_val.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert sorted(row["filter"] for row in rows) == sorted(FILTERS)
    assert {int(row["samples"]) for row in rows} == {81}
