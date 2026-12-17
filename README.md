<a name="rfs-filters"></a>

# Random finite set filters for multi-object tracking on nuScenes

**RFS Filters** is a Python package for comparing eight trackers on the
[nuScenes dataset](nuScenes/) or in [simulation](simulation/).
[Try a four-frame example](#try-the-nuscenes-format-without-downloading-data)
to see how GNN-PMB keeps a car’s track ID when the detector misses it.

A random finite set (RFS) models both the number of objects and their states.
[Compare five RFS filters](#read-a-filter) (GM-PHD, GM-CPHD, PMB, PMBM and GNN-PMB)
with three classical data association methods (GNN, PDA and JPDA).
All eight accept [2D or 3D Cartesian positions](#track-in-3d) and
[nonlinear range and bearing observations](#track-from-range-and-bearing).

[Run nuScenes mini](nuScenes/README.md#run-on-nuscenes-mini) · [Filter implementations](rfs_filters/filters/) ·
[Version 1.1](https://github.com/BaiLiping/RFS_Filters/releases/tag/v1.1) ·
[Citation](CITATION.cff) · [MIT License](LICENSE)

## nuScenes results

The **October 2022 validation run** recorded **0.761 AMOTA** and **0.562 m AMOTP**
over **6,019 samples**. Buses had the highest tracking accuracy (0.873 AMOTA).
Cars had the smallest position error (0.339 m AMOTP).

<a href="nuScenes/results/README.md#full-validation">
  <picture>
    <source media="(max-width: 950px)" srcset="nuScenes/results/val-compact.svg">
    <img alt="Archived nuScenes validation results for seven classes, with 78.5% recall and 602 ID switches. Open the full table." src="nuScenes/results/val.svg">
  </picture>
</a>

The [archived log](https://bailiping.com/multitarget-tracking/assets/validation-results.txt)
does not identify the exact detector checkpoint or all tracker settings.
This version has been verified on the mini split. The full validation score
remains a historical result.

**Reproducible mini validation.** On 81 samples with Megvii detections,
PMBM reached **0.724 AMOTA** and GNN-PMB reached **0.720 AMOTA**.
These two scenes are a small subset of the full validation split. Use the
[mini results](nuScenes/results/README.md#mini-validation) to compare all eight modes on the same inputs.

[All results and CSVs](nuScenes/results/) ·
[Run mini validation](nuScenes/README.md#run-on-nuscenes-mini) ·
[Visual analysis](https://bailiping.com/multitarget-tracking/) ·
[Slides](https://bailiping.com/multitarget-tracking/presentation.html)

## Repository layout

| Directory | Start here |
| --- | --- |
| [`nuScenes/`](nuScenes/) | [Track detector boxes](nuScenes/tracking.py), try the [example inputs](nuScenes/examples/) or inspect [results](nuScenes/results/). |
| [`simulation/`](simulation/) | [Generate scenarios](simulation/scenarios.py) and [compare filters](simulation/experiment.py) on identical measurements. |
| [`rfs_filters/`](rfs_filters/) | Read a [filter](#read-a-filter), its [model](rfs_filters/model.py) and the [shared utilities](rfs_filters/util/). |

## Get started

Use Python 3.10 or newer. Python 3.12 works for both workflows. Run the examples
from the repository root in an activated virtual environment.

```bash
git clone --depth 1 https://github.com/BaiLiping/RFS_Filters.git
cd RFS_Filters
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[plot]"
```

If your Python installation lacks `venv` or `ensurepip`, you can create the
environment with `uv venv --python 3.12 --seed .venv` before activation.
The core package uses NumPy, SciPy and a pinned Git revision of
[Bayesian Filter](https://github.com/BaiLiping/Bayesian_Filter/tree/v0.1.0).
Git is required for installation. Install the core with
`python -m pip install -e .` and omit `--plot` below.

### Try the nuScenes format without downloading data

```bash
rfs-nuscenes --index nuScenes/examples/dataset_info.json --split demo \
  --detections nuScenes/examples/detections.json --output results/demo.json
```

This small [synthetic example](nuScenes/examples/) follows one car for four
samples. Look for `street_car_1` in `results/demo.json`. The tracker predicts
the car through a missing observation at `frame-2`. For real data, follow the
[mini validation walkthrough](nuScenes/README.md#run-on-nuscenes-mini).

### Compare two filters on the same crossing

```bash
rfs-simulate --scenario crossing --filters gm-phd pmbm --seed 7 \
  --output results/crossing.csv --plot results/crossing.png
```

Four targets meet at scan 50. In this trial, GM-PHD reports no targets at the
crossing and PMBM reports four. The lower panel shows how this affects GOSPA,
a distance that penalizes position errors, missed targets and false estimates.
Lower is better. Try `--filters all --trials 5` to compare multiple seeds.

![Four crossing tracks with clutter and the per-scan GOSPA curves for GM-PHD and PMBM](simulation/crossing.png)

## Read a filter

Start at `step()` in the file of interest. It shows the order of operations
for a single scan. Both runners accept the eight modes below.

| Name | Implementation | What happens when two tracks compete for a measurement? |
| --- | --- | --- |
| `gnn` | [Global nearest neighbour](rfs_filters/filters/gnn.py) | Select one globally consistent assignment. |
| `pda` | [Probabilistic data association](rfs_filters/filters/pda.py) | Update tracks independently using weighted observations. |
| `jpda` | [Joint probabilistic data association](rfs_filters/filters/jpda.py) | Average over feasible joint assignments in each group. |
| `gm-phd` | [Gaussian mixture PHD](rfs_filters/filters/gm_phd.py) | Divide the observation's intensity among possible sources. |
| `gm-cphd` | [Cardinalized PHD](rfs_filters/filters/gm_cphd.py) | Also estimate the distribution of the number of targets. |
| `pmb` | [Poisson multi-Bernoulli](rfs_filters/filters/pmb.py) | Approximate association probabilities by belief propagation. |
| `pmbm` | [Poisson multi-Bernoulli mixture](rfs_filters/filters/pmbm.py) | Keep alternative assignment histories across scans. |
| `gnn-pmb` | [Single-hypothesis PMBM](rfs_filters/filters/pmbm.py) | Keep only the best global hypothesis at each scan. |

The [model](rfs_filters/model.py) defines inputs and outputs. The shared
[utilities](rfs_filters/util/) handle Gaussian calculations, mixture operations,
local track hypotheses, assignment and scoring. See the [filter guide](docs/filters.md)
for a comparison of the algorithms.

```python
from rfs_filters import Detection, make_filter

tracker = make_filter("gnn")
tracker.step([Detection(10, 5, vx=2)])  # A first hit starts a tentative track.
tracks = tracker.step([Detection(11, 5)], dt=0.5)
print(tracks[0].track_id, tracks[0].mean.tolist())  # 1 [11.0, 5.0, 2.0, 0.0]
```

Use a new tracker for each independent sequence. Pass elapsed seconds as `dt`
and an empty list for a scan with no detections. The default state order is
`[x, y, vx, vy]` in metres and metres per second.

## Track in 3D

Set `Model(dimensions=3)` and pass height as `z=` on every observation.
The third positional argument of `Detection` still means `vx`. Velocities
initialize tracks. Subsequent position updates estimate all three velocities.

```python
from rfs_filters import Detection, Model, make_filter

tracker = make_filter("gnn", model=Model(dimensions=3))
tracker.step([Detection(10, 5, z=20, vx=2, vz=-1)])
tracks = tracker.step([Detection(11, 5, z=19.5)], dt=0.5)
print(tracks[0].mean.tolist())  # [11.0, 5.0, 19.5, 2.0, 0.0, -1.0]
```

Both runners accept `--dimensions 3`. Try a crossing with all eight modes.

```bash
rfs-simulate --dimensions 3 --filters all --seed 7 --output results/spatial.csv
```

The [model guide](docs/filters.md#choosing-the-dimension) covers 3D birth
priors, noise, clutter density and scoring. The published results above
use the original planar settings.

## Track from range and bearing

Select `measurement_model="range-bearing"` to use an extended Kalman
measurement update. Specify range in metres and angles in radians.

```python
from math import pi
from rfs_filters import Model, RangeBearing, make_filter

sensor = Model(measurement_model="range-bearing", sensor_position=(10, 5))
tracker = make_filter("gnn", model=sensor)
tracker.step([RangeBearing(20, pi / 2, vy=1)])
tracks = tracker.step([RangeBearing(21, pi / 2)])
print(tracks[0].mean.round(3).tolist())  # [10.0, 26.0, 0.0, 1.0]
```

In 3D pass `dimensions=3` and supply elevation as the third observation
coordinate. [Sensor conventions and noise units](docs/filters.md#range-and-bearing)
apply to all eight filters. Try both dimensions in the simulator.

```bash
rfs-simulate --measurement-model range-bearing --filters pmbm pmb --seed 7
rfs-simulate --measurement-model range-bearing --dimensions 3 --filters all --seed 7
```

## Test and contribute

```bash
python -m pip install -e ".[dev,plot]"
python -m pytest -q
ruff check .
ruff format --check .
```

The tests use generated inputs and small, hand-written examples. Installing
the [nuScenes extra](nuScenes/README.md) also enables the optional 3D overlap
test. When adding a filter, keep its main steps together, register it in
[filters/__init__.py](rfs_filters/filters/__init__.py) and test both workflows.

## History and license

This release replaces the original experiment scripts. The
[archived revision](https://github.com/BaiLiping/RFS_Filters/tree/51c2ba97fbc2a855f363089aff9ec24f2a5009fb)
preserves the historical implementations and results. The new defaults and
numerical fixes change some outputs. See [what changed](docs/filters.md#moving-from-the-original-scripts).

The [v1.1 release](https://github.com/BaiLiping/RFS_Filters/tree/v1.1) has the
earlier directory layout. This checkout keeps both workflows at the repository
root. The installed commands and Python import paths remain compatible.
If you use the release in a paper, see [CITATION.cff](CITATION.cff).

Liping Bai's code is released under the [MIT License](LICENSE).
The original work drew on Ángel F. García-Fernández's
[MATLAB implementations](https://github.com/Agarciafernandez/MTT).
See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and terms.
