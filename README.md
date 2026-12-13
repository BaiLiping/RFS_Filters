# RFS Filters

[Version 1.1 · Downloads and release notes](https://github.com/BaiLiping/RFS_Filters/releases/tag/v1.1) ·
[Cite this software](CITATION.cff) · [MIT License](LICENSE)

Follow a set of moving targets through clutter, missed observations and crossings.
This Python package puts classical data association and random finite set (RFS)
filters behind the same one-scan interface. Each algorithm lives in one file.
Both experiments use the same implementations.

- [Simulation](docs/simulation.md) compares filters on identical measurements and
  scores their position and target-count errors.
- [nuScenes](docs/nuscenes.md) turns 3D detector boxes into tracking results
  and walks through evaluation with the official devkit.

[Jump to the implementations](#read-a-filter) ·
[Project page and visual analysis](https://bailiping.com/multitarget-tracking/) ·
[Slides](https://bailiping.com/multitarget-tracking/presentation.html) ·
[Filter guide and changes from the original code](docs/filters.md)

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
The core package needs only NumPy and SciPy. You can install it with
`python -m pip install -e .` and omit `--plot` below.

### Compare two filters on the same crossing

```bash
rfs-simulate --scenario crossing --filters gm-phd pmbm --seed 7 \
  --output results/crossing.csv --plot results/crossing.png
```

Four targets meet at scan 50. In this trial, GM-PHD reports no targets at the
crossing and PMBM reports four. The lower panel shows how this affects GOSPA,
a distance that penalizes position errors, missed targets and false estimates.
Lower is better. Try `--filters all --trials 5` to compare multiple seeds.

![Four crossing tracks with clutter and the per-scan GOSPA curves for GM-PHD and PMBM](docs/crossing.png)

### Try the nuScenes format without downloading data

```bash
rfs-nuscenes --index examples/nuscenes/dataset_info.json --split demo \
  --detections examples/nuscenes/detections.json --output results/demo.json
```

This small [synthetic example](examples/nuscenes/) follows one car for four
samples. Look for `street_car_1` in `results/demo.json`. The tracker predicts
the car through a missing observation at `frame-2`. For real data, follow the
[mini validation walkthrough](docs/nuscenes.md#run-on-nuscenes-mini).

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
local track hypotheses, assignment and scoring. Dataset handling stays in the
[nuScenes runner](rfs_filters/nuscenes/tracking.py) and synthetic experiments
stay in the [simulation runner](rfs_filters/simulation/experiment.py).

```python
from rfs_filters import Detection, make_filter

tracker = make_filter("gnn")
tracker.step([Detection(10, 5, vx=2)])  # A first hit starts a tentative track.
tracks = tracker.step([Detection(11, 5)], dt=0.5)
print(tracks[0].track_id, tracks[0].mean.tolist())  # 1 [11.0, 5.0, 2.0, 0.0]
```

Use a new tracker for each independent sequence. Pass elapsed seconds as `dt`
and an empty list for a scan with no detections. The state order is
`[x, y, vx, vy]` in metres and metres per second.

## Test and contribute

```bash
python -m pip install -e ".[dev,plot]"
python -m pytest -q
ruff check .
ruff format --check .
```

The tests use generated inputs and small, hand-written examples. Installing
the [nuScenes extra](docs/nuscenes.md) also enables the optional 3D overlap
test. When adding a filter, keep its main steps together, register it in
[filters/__init__.py](rfs_filters/filters/__init__.py) and test both workflows.

## History and license

This release replaces the original experiment scripts. The
[archived revision](https://github.com/BaiLiping/RFS_Filters/tree/51c2ba97fbc2a855f363089aff9ec24f2a5009fb)
preserves the historical implementations and results. The new defaults and
numerical fixes change some outputs. See [what changed](docs/filters.md#moving-from-the-original-scripts).

If you use this version in a paper, cite Liping Bai, *RFS Filters*, version 1.1
(2026). The [citation file](CITATION.cff) includes the versioned release URL.

Liping Bai's code is released under the [MIT License](LICENSE).
The original work drew on Ángel F. García-Fernández's
[MATLAB implementations](https://github.com/Agarciafernandez/MTT).
See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and terms.
