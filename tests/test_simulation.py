"""Exercise the common simulation entry point, including packaging-independent CLI use."""

import csv
import sys

import numpy as np
import pytest

from rfs_filters import FILTERS, Detection, Model, make_filter
from rfs_filters.simulation.__main__ import main
from rfs_filters.simulation.experiment import run_trial


@pytest.mark.parametrize(
    "name, options",
    [
        ("gm-phd", {"merge_gate": float("nan")}),
        ("gm-cphd", {"prune_threshold": float("nan")}),
        ("gm-phd", {"max_components": 1.5}),
        ("gm-cphd", {"max_targets": 0}),
        ("gnn", {"confirmation_hits": 0}),
        ("pda", {"max_misses": 1.5}),
        ("jpda", {"max_events": 2.5}),
        ("pmb", {"tolerance": float("nan")}),
        ("pmb", {"max_iterations": 0}),
        ("pmbm", {"max_hypotheses": 1.5}),
    ],
)
def test_invalid_filter_limits_are_rejected_at_construction(name, options):
    with pytest.raises(ValueError):
        make_filter(name, **options)


def test_legacy_filter_names_use_their_canonical_configuration():
    assert make_filter("pmbmgnn").max_hypotheses == make_filter("gnn-pmb").max_hypotheses == 1
    assert type(make_filter("spa")) is type(make_filter("pmb"))


@pytest.mark.parametrize("name", FILTERS)
def test_all_filters_run_on_empty_and_populated_scans(name):
    tracker = make_filter(name)
    for scan in [[], [Detection(75, 110)], [], [Detection(76, 110)], []]:
        estimates = tracker.step(scan)
        assert all(e.mean.shape == (4,) and np.all(np.isfinite(e.mean)) for e in estimates)
    with pytest.raises(ValueError, match="dt"):
        tracker.step([], dt=0)


def test_trials_are_paired_and_filter_order_does_not_change_results():
    first = run_trial(["gm-phd", "pmbm"], scans=8, seed=7)
    second = run_trial(["pmbm", "gm-phd"], scans=8, seed=7)
    assert first.scores == second.scores
    for a, b in zip(first.frames, second.frames, strict=True):
        np.testing.assert_array_equal(a.measurements, b.measurements)


def test_csv_records_each_scan_and_trial(monkeypatch, tmp_path):
    output = tmp_path / "nested" / "scores.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rfs-simulate",
            "--filters",
            "all",
            "--scans",
            "6",
            "--trials",
            "2",
            "--seed",
            "12",
            "--output",
            str(output),
        ],
    )
    main()
    with output.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * 6 * len(FILTERS)
    assert {row["filter"] for row in rows} == set(FILTERS)
    assert {row["seed"] for row in rows} == {"12", "13"}
    for row in rows:
        total = sum(float(row[field]) for field in ("localization_sq", "missed_sq", "false_sq"))
        assert float(row["gospa"]) ** 2 == pytest.approx(total)
        if row["filter"] == "pmb":
            assert row["bp_converged"] in ("True", "False")
        else:
            assert row["bp_converged"] == ""


def test_pmb_iteration_limit_is_visible_in_stderr_and_csv(tmp_path, monkeypatch, capsys):
    output = tmp_path / "capped.csv"
    tracker = make_filter("pmb", max_iterations=1)
    monkeypatch.setattr(
        "rfs_filters.simulation.experiment.simulation_filter", lambda *_: tracker
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["rfs-simulate", "--filters", "pmb", "--scans", "3", "--output", str(output)],
    )
    main()
    assert "iteration limit" in capsys.readouterr().err
    with output.open() as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["bp_converged"] == "True"  # No existing tracks at birth.
    assert rows[1]["bp_converged"] == "False"


def test_optional_headless_plot(tmp_path):
    pytest.importorskip("matplotlib")
    from rfs_filters.simulation.plot import plot_results

    trials = [run_trial(["pmb", "gm-cphd"], scans=3, seed=i) for i in range(2)]
    path = tmp_path / "plot.png"
    plot_results(path, trials, "crossing")
    assert path.read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("flag", ["--output", "--plot"])
def test_output_directory_is_reported_as_a_usage_error(flag, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rfs-simulate", flag, "."])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert f"{flag} needs a file name" in capsys.readouterr().err


def test_default_plot_extension_cannot_overwrite_csv(monkeypatch, tmp_path):
    output = tmp_path / "plot.png"
    output.write_text("existing result")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rfs-simulate",
            "--scans",
            "1",
            "--plot",
            str(tmp_path / "plot"),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert output.read_text() == "existing result"


@pytest.mark.parametrize(
    "params",
    [
        {"gate": 0},
        {"detection_probability": 1.1},
        {"survival_probability": -1},
        {"measurement_variance": (0, 1)},
        {"clutter_density": 0},
        {"velocity_std": 0},
    ],
)
def test_model_rejects_invalid_probabilities_and_scales(params):
    with pytest.raises(ValueError):
        Model(**params)
