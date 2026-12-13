"""Compare point-target filters on identical simulated measurements."""

import argparse
import sys
from pathlib import Path

from rfs_filters.filters import FILTERS, canonical_name

from .experiment import mean_distances, run_trial, write_metrics
from .scenarios import SCENARIOS


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rfs-simulate",
        description=__doc__,
        epilog="Try rfs-simulate --scenario crossing --filters gm-phd pmbm --seed 7",
    )
    parser.add_argument(
        "--filters",
        nargs="+",
        default=["gm-phd"],
        metavar="NAME",
        help="Choose " + ", ".join(FILTERS) + ", or all (default gm-phd)",
    )
    parser.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default="crossing",
        metavar="NAME",
        help="Choose " + ", ".join(SCENARIOS) + " (default crossing)",
    )
    parser.add_argument(
        "--dimensions", type=int, choices=(2, 3), default=2, help="Spatial axes (default 2)"
    )
    parser.add_argument(
        "--measurement-model",
        choices=("cartesian", "range-bearing"),
        default="cartesian",
        help="Sensor coordinates (default cartesian)",
    )
    parser.add_argument("--scans", type=int, default=101, help="Frames per trial (default 101)")
    parser.add_argument(
        "--trials", type=int, default=1, help="Independent Monte Carlo trials (default 1)"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="First trial seed, incremented by one per trial"
    )
    parser.add_argument(
        "--clutter-rate", type=float, default=10, help="Expected false detections per scan"
    )
    parser.add_argument("--output", type=Path, help="Save per-scan scores to this CSV file")
    parser.add_argument("--plot", type=Path, help="Save a figure, e.g. results/crossing.png")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.plot and args.plot.is_dir():
        parser.error("--plot needs a file name")
    if args.output and args.output.is_dir():
        parser.error("--output needs a file name")
    # Resolve the default extension before checking for collisions with the CSV.
    if args.plot and not args.plot.suffix:
        args.plot = args.plot.with_suffix(".png")
    if args.output and args.plot and args.output.resolve() == args.plot.resolve():
        parser.error("Choose different paths for the CSV and the figure")

    try:
        names = (
            list(FILTERS)
            if args.filters == ["all"]
            else [canonical_name(f) for f in args.filters]
        )
        if len(set(names)) != len(names):
            parser.error("Select each filter only once")
        trials = [
            run_trial(
                names,
                scenario=args.scenario,
                seed=args.seed + i,
                scans=args.scans,
                clutter_rate=args.clutter_rate,
                dimensions=args.dimensions,
                measurement_model=args.measurement_model,
            )
            for i in range(args.trials)
        ]
        print(
            f"{args.scenario} | {args.dimensions}D {args.measurement_model} | {args.scans} scan{'s' if args.scans > 1 else ''} | "
            f"{args.trials} trial{'s' if args.trials > 1 else ''} | first seed {args.seed}"
        )
        print("Filter       Mean GOSPA (m)")
        for name in names:
            print(f"{name:<12} {mean_distances(trials, name).mean():>10.3f}")
        for trial in trials:
            capped = [i for i, ok in enumerate(trial.bp_converged) if not ok]
            if capped:
                print(
                    f"PMB reached the iteration limit at seed {trial.seed}, scans {capped}. "
                    "These estimates use the last approximate marginals.",
                    file=sys.stderr,
                )
        if args.output:
            write_metrics(args.output, trials, args.scenario, args.clutter_rate)
        if args.plot:
            from .plot import plot_results

            plot_results(args.plot, trials, args.scenario)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
