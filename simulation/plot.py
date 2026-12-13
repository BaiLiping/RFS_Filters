"""Headless plotting for a simulation comparison. Matplotlib is optional."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from rfs_filters.model import Model
from rfs_filters.util.range_bearing import cartesian

from .experiment import Trial, mean_distances

_COLORS = (
    "#00689D",
    "#C4481B",
    "#008264",
    "#81539F",
    "#997000",
    "#AA3260",
    "#144B52",
    "#695042",
)


def plot_results(path: Path, trials: Sequence[Trial], scenario: str) -> None:
    """Show one trial in space and average the framewise GOSPA curves over all trials."""
    try:
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator
    except ImportError as exc:
        raise ImportError("Install plotting support with pip install '.[plot]'") from exc

    first = trials[0]
    names = list(first.estimates)
    columns = min(3, len(names))
    rows = (len(names) + columns - 1) // columns
    figure = Figure(figsize=(max(7, 4.65 * columns), 4.25 * rows + 3.2), layout="constrained")
    grid = figure.add_gridspec(rows + 1, columns, height_ratios=[1.6] * rows + [1])
    title = scenario.replace("-", " ").capitalize()
    d = first.frames[0].measurements.shape[1]
    if d == 3:
        title += " in 3D"
    if first.measurement_model == "range-bearing":
        title += "  ·  Range and bearing"
    scans = len(first.frames)
    figure.suptitle(
        f"{title}  ·  {scans} scan{'s' if scans > 1 else ''}",
        weight="bold",
        color="#182A3A",
        size=16,
    )

    truth = np.vstack([frame.truth[:, :d] for frame in first.frames])
    measurements = np.vstack([frame.measurements for frame in first.frames])
    if first.measurement_model == "range-bearing":
        sensor = Model(dimensions=d, measurement_model=first.measurement_model)
        measurements = cartesian(measurements, sensor)
    # Keep common limits, expanding past the surveillance region for long runs.
    # Polar clutter extends behind the sensor. Keep the target region legible.
    all_points = np.vstack([truth, [0] * d, [300] * d])
    limits = (all_points.min() - 5, all_points.max() + 5)
    if first.measurement_model == "range-bearing":
        measurements = measurements[
            np.all((measurements >= limits[0]) & (measurements <= limits[1]), axis=1)
        ]
    errors = figure.add_subplot(grid[-1, :])
    for i, name in enumerate(names):
        options = {"projection": "3d", "computed_zorder": False} if d == 3 else {}
        axis = figure.add_subplot(grid[i // columns, i % columns], **options)
        color = _COLORS[i]
        estimates = np.vstack(first.estimates[name])
        if d == 3:
            estimates = estimates[
                np.all(
                    (estimates[:, :d] >= limits[0]) & (estimates[:, :d] <= limits[1]), axis=1
                )
            ]
        axis.scatter(*measurements.T, s=4, c="#C7D2DB", lw=0, label="Measurements")
        axis.scatter(*truth.T, s=12, c="#172F47", lw=0, label="Truth", zorder=2)
        axis.scatter(
            *estimates[:, :d].T,
            s=18 if d == 3 else 10,
            marker="+",
            color=color,
            lw=1.1,
            label="Estimates",
            zorder=3,
        )
        axis.set(xlim=limits, ylim=limits, xlabel="x (m)", ylabel="y (m)")
        if d == 3:
            axis.set(zlim=limits, zlabel="z (m)")
            axis.set_box_aspect((1, 1, 1))
            axis.locator_params(nbins=4)
        else:
            axis.set_aspect("equal")
        axis.set_title(
            f"{name.upper()}  ·  seed {first.seed}", color=color, weight="bold", size=12
        )
        axis.legend(
            loc="upper center" if d == 3 else "lower center",
            ncols=3,
            fontsize=8,
            framealpha=0.93,
            handletextpad=0.15,
            columnspacing=0.8,
            markerscale=1.5,
        )

        values = mean_distances(trials, name)
        label = f"{name.upper()}   {values.mean():.3f} m"
        errors.plot(
            values, label=label, color=color, lw=1.7, marker="o" if len(values) == 1 else None
        )

    count = len(trials)
    errors.set_title(
        f"Mean GOSPA per scan over {count} trials" if count > 1 else "GOSPA per scan",
        loc="left",
        size=11,
        weight="bold",
        color="#182A3A",
    )
    errors.set(xlabel="Scan", ylabel="GOSPA (m)", ylim=(0, None))
    if scans == 1:
        errors.set_xticks([0])
    else:
        errors.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True, steps=[1, 2, 5, 10]))
    errors.margins(x=0.015)
    errors.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.26),
        ncols=min(4, len(names)),
        frameon=False,
        fontsize=9,
    )
    for axis in figure.axes:
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=9, colors="#42586E")
        if axis.name == "3d":
            continue
        axis.grid(color="#E2E9F0", lw=0.65)
        axis.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color("#BDCAD6")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=155)
