# Simulation

[Start here](../README.md#get-started) · [Filter guide](../docs/filters.md) · [nuScenes](../nuScenes/README.md)

Run one experiment with several filters to give them identical target paths,
missed detections, clutter and measurement order. Within a trial the trackers
see only shuffled observations. Ground truth stays in the scorer.

```bash
rfs-simulate --scenario crossing --filters all --scans 101 \
  --trials 2 --seed 7 --clutter-rate 10 \
  --output results/all.csv --plot results/all.png
```

This command uses seeds 7 and 8. The CSV contains 1,616 rows of scores
(8 modes × 101 scans × 2 trials). The position panels show the first trial.
The bottom curves average distances over trials at each scan. The terminal
reports the arithmetic mean across scans and trials. Use `--help` for options.
From the repository root you can also run `python -m simulation`.
The installed package still supports `python -m rfs_filters.simulation`.

### Run in 3D

```bash
rfs-simulate --dimensions 3 --scenario crossing --filters all --seed 7 \
  --output results/spatial.csv --plot results/spatial.png
```

Every scenario supports `--dimensions 3` or `run_trial(..., dimensions=3)`.
The generator adds vertical position, velocity and independent acceleration.
The crossing is at (150, 150, 150) m. Clutter occupies a 300 m cube.
The resulting states have columns `[x, y, z, vx, vy, vz]`. GOSPA includes
height. Spatial CSVs add a `dimensions` column. Without this option the
runner uses the original planar experiment and CSV format.

### Simulate range and bearing

```bash
rfs-simulate --measurement-model range-bearing --dimensions 3 --filters pmbm pmb \
  --seed 7 --output results/bearings.csv --plot results/bearings.png
```

Use either dimension with `--measurement-model range-bearing`. The sensor
is at the origin and faces +x. Noise is applied directly to range (1 m
standard deviation), azimuth (1°) and, in 3D, elevation (1°). Clutter is
uniform over range from zero to the diagonal of the 300 m square or cube,
azimuth from −π to π, and elevation from −π/2 to π/2 in 3D.

The trial's measurement rows contain metres and radians. The figure
converts them back to Cartesian positions for display and focuses on the
target region. GOSPA still uses Euclidean position error in metres.
The [sensor guide](../docs/filters.md#range-and-bearing) explains the
likelihood units and linearization. nuScenes detector boxes stay Cartesian.

## Choose a scenario

Each scan advances time by one second. The crossing scenarios put the
encounter at zero-based scan `scans // 2` and propagate motion in both time
directions from that configuration. For long experiments, targets may leave
the region where clutter is generated.

| `--scenario` | What to look for |
| --- | --- |
| `separated` | Four tracks start apart. Inspect initialization and false tracks. |
| `crossing` | All four targets meet at (150, 150) m. Look for lost estimates as they separate. |
| `varying` | The first disappearance occurs at scan 30 and the first birth at scan 60. Use 301 scans for the full schedule. |
| `crossing-varying` | The count changes on both sides of the crossing. Use 241 scans to see every scheduled event. |
| `proximity` | Nearby targets travel in similar directions. Watch for coalescing tracks. |
| `multiple-changes` | Two targets can leave just as two arrive. Use 161 scans to include changes 80 scans away from the midpoint. |

The [generator](scenarios.py) draws independent
x and y accelerations with standard deviation 0.1 m/s². The same draw updates
both position and velocity. Each target is observed with probability 0.9 and
position noise of standard deviation 1 m per axis. The false alarm count is
Poisson with mean `--clutter-rate`. False positions are uniform in a 300 m ×
300 m square. Separate random streams keep target motion fixed when you
change the sensor settings.

## Read the score

The [GOSPA implementation](../rfs_filters/util/gospa.py) compares **sets of
positions** at each scan. It ignores velocity and track identity. A switch of
two labels alone leaves this score unchanged.

The defaults are cutoff 10 m, order 2 and α = 2. A matched pair closer than
10 m contributes its squared distance to `localization_sq`. Each missed target
adds 50 m² to `missed_sq`. Each false track adds 50 m² to `false_sq`. Pairs
at or beyond the cutoff count as a miss and a false track.

```text
gospa = sqrt(localization_sq + missed_sq + false_sq)
```

In the [README example](../README.md#compare-two-filters-on-the-same-crossing),
scan 50 has four true targets and zero GM-PHD estimates. The four misses
give √200 ≈ 14.142 m. The single-trial mean is 4.682 m for GM-PHD and 1.945 m
for PMBM. Use more trials before drawing conclusions about performance.

For the metric definition, see [Rahmathullah, García-Fernández and Svensson
(2017)](https://arxiv.org/abs/1601.05585).

![Crossing tracks and per-scan GOSPA with GM-PHD and PMBM](crossing.png)

## Inspect one scan in Python

```python
from rfs_filters.simulation.experiment import run_trial

trial = run_trial(["gm-phd", "pmbm"], scenario="crossing", seed=7)
frame = trial.frames[50]
print(frame.truth.shape, frame.measurements.shape)
for name, scores in trial.scores.items():
    states = trial.estimates[name][50]
    print(name, len(states), scores[50].distance, scores[50].assignment)
```

The assignment maps truth row indices to estimate row indices in this scan.
Each state array has columns `[x, y, vx, vy]`. The frame also exposes
`observations` and `clutter` separately for inspection.

## Reproduce the settings

The [trial runner](experiment.py) constructs a fresh
tracker for every seed. Its `simulation_filter` function sets the broad
spatial birth priors, gate sizes and hypothesis budgets for these experiments.
Use that function to reproduce CLI settings in a custom loop. Calling
`make_filter` directly uses the more general [model defaults](../rfs_filters/model.py).
For a zero-clutter trial, the generator produces no false alarms and the
trackers use a small positive density to keep likelihood ratios defined.

The PMB simulation stops message passing at convergence or after 3,000
iterations in 2D and 10,000 in 3D. The lower clutter density in a cube
can slow convergence at the crossing.
A difficult crossing can reach the limit. The terminal lists the affected
seed and scans, and `bp_converged` is `False` on those rows. This column is
blank for other filters. A capped scan uses the last approximate marginals.
