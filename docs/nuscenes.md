# Tracking on nuScenes

[Get started](../README.md#get-started) · [Filter guide](filters.md) · [Simulation](simulation.md)

The [runner](../rfs_filters/nuscenes/tracking.py) takes precomputed detections
in the global coordinate frame. It estimates planar position and velocity and
writes a [nuScenes tracking submission](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md#results-format).
Detector training, inference from raw sensor data and benchmark submission are
outside this workflow.

## Try a four-sample scene

Install the [core package](../README.md#get-started), then run the following
from the repository root. This example needs no external data or devkit.

```bash
rfs-nuscenes --index examples/nuscenes/dataset_info.json --split demo \
  --detections examples/nuscenes/detections.json --output results/demo.json
python -m json.tool results/demo.json
```

The [timeline](../examples/nuscenes/dataset_info.json) and
[detector boxes](../examples/nuscenes/detections.json) are hand-written.
A car moving at 2 m/s is last seen at x = 11 m before a 0.4 s gap.
At `frame-2` the detector supplies `[]`. The default GNN-PMB tracker predicts
x = 11.8 m and keeps ID `street_car_1`. There are four output boxes.

## Run on nuScenes mini

Use a Python 3.12 virtual environment. The extra installs the official devkit,
Shapely for optional duplicate suppression, and the evaluation dependencies.
It constrains NumPy to the 1.x series for devkit compatibility.

```bash
python -m pip install -e ".[nuscenes]"
```

1. Obtain **v1.0-mini** from [nuScenes](https://www.nuscenes.org/nuscenes#download)
   and extract it under a local data directory. Keep the version directory
   and the accompanying `maps/` directory in place for evaluation.
2. Get the **Megvii detections** from the devkit's
   [baseline table](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md#baselines).
   Extract `megvii_val.json` into the data directory. The file covers the
   full validation split. The runner selects the two mini validation scenes.
3. Set `DATA` to the parent of `v1.0-mini/` and run the tracker.

```bash
DATA=/path/to/nuscenes
rfs-nuscenes --dataroot "$DATA" --version v1.0-mini --split mini_val \
  --detections "$DATA/megvii_val.json" --filter gnn-pmb \
  --output results/mini_val.json
```

The [timeline loader](../rfs_filters/nuscenes/scenes.py) reads only
`v1.0-mini/scene.json` and `v1.0-mini/sample.json`. It obtains the split
names from the devkit and follows each scene's sample links in time order.
The tracker never opens the ground-truth annotations. Inference also works
via `python -m rfs_filters.nuscenes` with the same arguments.

| `--version` | `--split` options | Default split |
| --- | --- | --- |
| `v1.0-mini` | `mini_train`, `mini_val` | `mini_val` |
| `v1.0-trainval` | `train`, `val` | `val` |
| `v1.0-test` | `test` | `test` |

For an existing `dataset_info.json`, use `--index FILE --split NAME` in
place of `--dataroot`. Under that split, `ordered_frame_info` and
`time_stamp_info` map the same scene keys to parallel lists of sample tokens
and integer timestamps in microseconds. The devkit is optional for this path.

## Evaluate a validation split

The official evaluator uses the full metadata, including annotations and maps.
Use the same dataset version and split as the tracker. Ground truth for the
test split is withheld.

```bash
python -m nuscenes.eval.tracking.evaluate results/mini_val.json \
  --dataroot "$DATA" --version v1.0-mini --eval_set mini_val \
  --output_dir results/mini_val_metrics --render_curves 0
```

Inspect `results/mini_val_metrics/metrics_summary.json`. For metric definitions,
see the [official evaluation protocol](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md#evaluation-metrics).

### Reference run on mini_val

The commands above ran on the 81 samples of scenes 0103 and 0916 with the
default parameters. To repeat a row, change `--filter` and give each run its
own output file and metrics directory. All runs used the same detections.
AMOTA measures tracking accuracy averaged over recall levels. AMOTP measures
position error in metres. Only two scenes contribute, and this split has no
evaluable trailers. These numbers serve as a reproducibility check.

| Filter | Output boxes | AMOTA ↑ | AMOTP (m) ↓ | ID switches |
| --- | ---: | ---: | ---: | ---: |
| `gnn` | 4,873 | 0.681 | 0.644 | 23 |
| `pda` | 4,357 | 0.536 | 0.915 | 36 |
| `jpda` | 4,075 | 0.610 | 0.920 | 38 |
| `gm-phd` | 3,010 | 0.562 | 0.960 | 84 |
| `gm-cphd` | 4,307 | 0.613 | 0.807 | 101 |
| `pmb` | 4,002 | 0.682 | 0.769 | 58 |
| `pmbm` | 4,208 | 0.724 | 0.630 | 29 |
| `gnn-pmb` | 4,225 | 0.720 | 0.634 | 25 |

The reference environment used Python 3.12.3, NumPy 1.26.4, SciPy 1.17.1,
nuscenes-devkit 1.2.0, motmetrics 1.4.0 and pandas 2.3.3. The SHA-256 of
the uncompressed `megvii_val.json` was
`e7a995c31692ac95a86b56208e0b5d82a4ab908df8d0a9b9474d70adb693eab4`.
Small numerical differences can change close assignments and track IDs.

The [project page](https://bailiping.com/multitarget-tracking/) reports an
archived 0.761 AMOTA on the full validation split. This release uses new
settings and a different evaluation subset. The historical score has not
been reproduced with this code.

## How a sample becomes a tracking record

1. **Read the detector file.** Follow the
   [nuScenes detection format](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md#results-format).
   Provide the five Boolean sensor flags in `meta` and a list for every selected
   sample token in `results`. An empty list means no detections. A missing key
   or a repeated key is an input error. Larger files can include other samples.
2. **Select boxes.** The seven tracking classes are bicycle, bus, car,
   motorcycle, pedestrian, trailer and truck. The runner ignores barrier,
   construction_vehicle and traffic_cone. Restrict a run with `--classes car
   pedestrian`. Apply a minimum score with `--min-score 0.3`. Optional
   `--nms-iou 0.5` suppresses lower-scoring boxes of the same class above
   that upright 3D overlap. Suppression is disabled by default.
3. **Update one tracker per scene and class.** Detector velocity initializes
   a new state. Later updates use xy observations and the measured time
   between samples. The RFS filters use a birth component at each retained
   detection. This is a measurement-driven initialization heuristic.
4. **Write boxes.** The [box adapter](../rfs_filters/nuscenes/boxes.py) uses
   filtered xy and velocity. Elevation, size, rotation and score come from
   a representative detector box. In a mixture the strongest component
   supplies that box, including a previous box when a miss dominates.
   Track IDs include scene and class. The output retains the 500 highest
   scores per sample at most.

GM-PHD and GM-CPHD estimate unlabeled sets. The [labeler](../rfs_filters/nuscenes/tracking.py)
links states to previous velocity predictions one-to-one within 2 m.
A gap in reported estimates starts a new ID. This step only affects reporting.

## Adjust the model

Pass `--config examples/nuscenes/settings.json` to try the
[example overrides](../examples/nuscenes/settings.json). The reference table
above uses the [built-in defaults](../rfs_filters/nuscenes/settings.py).
Changes in `default` apply first, then the class group and finally explicit
command-line overrides.

| Setting | Meaning |
| --- | --- |
| `measurement_std`, `acceleration_std` | Per-axis standard deviations in m and m/s². |
| `detection_probability`, `survival_probability` | Per-scan probabilities. A nonzero miss probability is required. |
| `clutter_rate`, `gate` | Mean false detections per 10,000 m² and a squared Mahalanobis gate. |
| `birth_rate`, `birth_position_std` | Expected birth mass per detection and its spatial spread in m. |
| `extraction_threshold` | GM-PHD component mass or PMB-family existence threshold. GM-CPHD uses its count distribution. |
| `confidence_threshold`, `use_score_as_pd` | PMB-family options for high-confidence births and using detector scores as detection probabilities. |
| `max_hypotheses` | Number of retained global hypotheses for PMBM. GNN-PMB always retains one. |
