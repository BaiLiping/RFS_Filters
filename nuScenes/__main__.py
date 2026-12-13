"""Command-line entry point for tracking a nuScenes detector submission."""

import argparse
from pathlib import Path

from rfs_filters.filters import FILTERS, canonical_name

from .json_io import read_json, write_submission
from .scenes import load_index, load_scenes
from .settings import CLASSES, load_settings
from .tracking import track

# Protect the original dataset tables, including optional annotations, while
# allowing the user to keep a tracking submission alongside them.
_DATASET_TABLES = (
    "attribute",
    "calibrated_sensor",
    "category",
    "ego_pose",
    "image_annotations",
    "instance",
    "lidarseg",
    "log",
    "map",
    "panoptic",
    "sample",
    "sample_annotation",
    "sample_data",
    "scene",
    "sensor",
    "visibility",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rfs-nuscenes",
        description=__doc__,
        epilog="See nuScenes/README.md for a four-sample example and the evaluation commands.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--dataroot", type=Path, help="Directory containing the nuScenes version folder"
    )
    source.add_argument(
        "--index", type=Path, help="Original dataset_info.json timeline or a small fixture"
    )
    parser.add_argument(
        "--version", choices=("v1.0-mini", "v1.0-trainval", "v1.0-test"), default="v1.0-mini"
    )
    parser.add_argument(
        "--split", help="Defaults to mini_val, val or test according to the version"
    )
    parser.add_argument(
        "--detections", required=True, type=Path, help="nuScenes detection JSON"
    )
    parser.add_argument("--output", required=True, type=Path, help="Destination tracking JSON")
    parser.add_argument(
        "--filter",
        type=canonical_name,
        choices=FILTERS,
        default="gnn-pmb",
        metavar="NAME",
        help="Choose " + ", ".join(FILTERS) + " (default gnn-pmb)",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        choices=CLASSES,
        default=CLASSES,
        metavar="CLASS",
        help="Choose from " + ", ".join(CLASSES) + " (default all seven)",
    )
    parser.add_argument("--config", type=Path, help="Per-class settings JSON")
    parser.add_argument(
        "--dimensions",
        type=int,
        choices=(2, 3),
        help="Track xy or xyz for every class (default 2)",
    )
    parser.add_argument(
        "--min-score", type=float, help="Override the minimum detector score for all classes"
    )
    parser.add_argument(
        "--nms-iou", type=float, help="Apply per-class upright 3D NMS above this IoU"
    )
    args = parser.parse_args()
    defaults = {"v1.0-mini": "mini_val", "v1.0-trainval": "val", "v1.0-test": "test"}
    split = args.split or defaults[args.version]
    inputs = [args.detections, args.index, args.config]
    if args.dataroot:
        inputs.extend(args.dataroot / args.version / f"{name}.json" for name in _DATASET_TABLES)
    if args.output.resolve() in {file.resolve() for file in inputs if file}:
        parser.error("Choose an output path distinct from input files and dataset tables")

    try:
        settings = load_settings(
            args.config,
            min_score=args.min_score,
            nms_iou=args.nms_iou,
            dimensions=args.dimensions,
        )
        if args.index:
            scenes = load_index(args.index, split)
        else:
            scenes = load_scenes(args.dataroot, args.version, split)
        detections = read_json(args.detections)
        submission = track(
            scenes, detections, args.filter, settings=settings, classes=args.classes
        )
        write_submission(args.output, submission)
    except (ImportError, ValueError, OSError) as exc:
        parser.error(str(exc))
    samples = submission["results"]
    boxes = sum(map(len, samples.values()))
    print(
        f"{args.filter} | {len(scenes)} scene{'s' if len(scenes) != 1 else ''} | "
        f"{len(samples)} sample{'s' if len(samples) != 1 else ''} | "
        f"{boxes} box{'es' if boxes != 1 else ''} written to {args.output}"
    )


if __name__ == "__main__":
    main()
