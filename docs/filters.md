# A guide to the filters

[Overview](../README.md#read-a-filter) · [Simulation](../simulation/README.md) · [nuScenes](../nuScenes/README.md)

Each tracker consumes one scan at a time through `step(detections, dt)`.
Start with [GNN](../rfs_filters/filters/gnn.py) to see a single assignment,
then compare what the other filters do with the same uncertainty.

## What goes into a scan?

An [observation](../rfs_filters/model.py) carries Cartesian or range-bearing
coordinates and optional velocity and score. Every filter uses a Cartesian
constant-velocity state. An elapsed interval
`dt` is measured in seconds. A scan with zero observations still advances time.

[Bayesian Filter](https://github.com/BaiLiping/Bayesian_Filter/tree/v0.1.0/bayesian_filter)
provides the Gaussian state, moment matching, motion, measurement geometry,
Kalman updates, point-target sum-product messages and GOSPA. The existing
[Gaussian routines](../rfs_filters/util/gaussian.py) keep their public imports
and handle tracker-specific initialization and diffuse priors. They predict motion,
project the state into measurement space, and compute one likelihood per
observation. A gate rejects observations beyond a threshold in **squared
Mahalanobis distance**. With model covariance `R`, pass the variances on
its diagonal as `measurement_variance`. The process model uses an acceleration
standard deviation. Survival and detection probabilities apply once per scan.

An [Estimate](../rfs_filters/model.py) contains a copy of the posterior mean,
an optional integer track ID, a weight and representative observation metadata.
The meaning of the weight depends on the filter family.

### Choosing the dimension

Set the spatial dimension on the model when you create the tracker.

| Model | Observations | State | Clutter density per scan |
| --- | --- | --- | --- |
| `Model()` | x, y | x, y, vx, vy | per m² |
| `Model(dimensions=3)` | x, y, z | x, y, z, vx, vy, vz | per m³ |

Use keyword arguments for `z` and `vz`. Planar tracking ignores the height
fields. Spatial tracking requires finite heights even on the first scan.
Each specified centre, velocity and variance tuple must have one entry per
axis. With empty centres the measurement-driven birth uses each detection's
position and velocity. Omitted velocities are zero.

```python
from rfs_filters import BirthModel, Model, make_filter
from rfs_filters.util.gospa import calculate_gospa

model = Model(
    dimensions=3,
    measurement_variance=(1.0, 1.0, 0.25),
    birth=BirthModel(centers=((5, 10, 4), (20, 10, 8)), position_std=3),
    clutter_density=2 / (50 * 50 * 20),
)
tracker = make_filter("pmbm", model=model)
score = calculate_gospa([[0, 0, 4]], [[0, 0, 7, 0, 0, 1]], dimensions=3)
assert score.distance == 3
```

The default clutter density is ten false hits per 300 m square or cube.
Choose a gate for the measurement dimension. For a Gaussian innovation,
the squared Mahalanobis distance follows a chi-squared distribution with one degree of freedom per observed axis.
A 99% gate is about 11.34 in 3D and 9.21 in 2D.

### Range and bearing

The default `measurement_model="cartesian"` takes `Detection` objects. For
`measurement_model="range-bearing"`, pass `RangeBearing` objects in sensor
coordinates. Use the same model for every observation in a scan.

| Dimensions | Observation order | Diagonal measurement variance | Clutter density per scan |
| --- | --- | --- | --- |
| 2 | range, azimuth | m², rad² | per m · rad |
| 3 | slant range, azimuth, elevation | m², rad², rad² | per m · rad² |

```python
from math import radians
from rfs_filters import Model, RangeBearing, make_filter

model = Model(
    dimensions=3,
    measurement_model="range-bearing",
    sensor_position=(10, -5, 2),
    sensor_yaw=radians(30),
    measurement_variance=(0.5**2, radians(1) ** 2, radians(2) ** 2),
)
tracker = make_filter("pmbm", model=model)
tracker.step([RangeBearing(80, radians(-10), radians(5))])
tracks = tracker.step([RangeBearing(81, radians(-9), radians(5))], dt=0.5)
```

The default sensor is at the origin facing +x. A positive yaw rotates it
toward +y. Azimuth is relative to that heading. Elevation is above the
horizontal plane, strictly between −π/2 and π/2. Range must be positive.
Both returned states and optional initial velocities use world coordinates.
The default sensor noise has standard deviations of 1 m and 1° per angle.

For displacement `(dx, dy, dz)` from the sensor to the predicted target,
range is the Euclidean norm. Bearing is `atan2(dy, dx) - sensor_yaw`.
Elevation is `atan2(dz, hypot(dx, dy))`. The [sensor Jacobian](https://github.com/BaiLiping/Bayesian_Filter/blob/v0.1.0/bayesian_filter/measurement/spherical.py)
propagates uncertainty into the [extended Kalman update](../rfs_filters/util/gaussian.py).
Gating, association likelihoods and corrections all use the same azimuth
residual wrapped to [−π, π). The covariance update uses Joseph form.

For a diffuse intensity component within three horizontal RMS spreads of
the sensor axis, the filter linearizes at each observation's inverse point.
It also does this for a predicted mean on the axis, where bearing is
undefined. This local Gaussian approximation keeps likelihoods in sensor
units. It can lose accuracy for large angular errors. New GNN, PDA and JPDA
tracks propagate the measurement covariance through the inverse Jacobian.

## Tracks and associations

Imagine two nearby predicted tracks and one detection inside both gates.

- [GNN](../rfs_filters/filters/gnn.py) solves one minimum-cost assignment.
  One track can claim the observation, or both can miss. The
  [assignment costs](../rfs_filters/util/assignment.py) include a separate
  miss column for each track.
- [PDA](../rfs_filters/filters/pda.py) lets the observation influence both
  tracks. Each track normalizes its own likelihoods against a miss.
  Confirmed tracks have priority over tentative tracks.
- [JPDA](../rfs_filters/filters/jpda.py) considers joint events in which each
  observation has at most one owner. It then averages the resulting states for
  each track. Disconnected gate groups are solved independently. By default
  it keeps up to 1,000 events per group, ranked by likelihood.

These filters use [hit and miss counters](../rfs_filters/util/tracks.py).
Only confirmed tracks appear in the output, with weight 1. In PDA and JPDA
a combined detection probability above 0.5 counts as a hit. In a long
symmetric encounter the probability can split almost equally. Both tracks
may expire even while observations continue.

## Intensity and target count

[GM-PHD](../rfs_filters/filters/gm_phd.py) describes where targets are likely
to be using a Gaussian mixture. The sum of its weights gives the expected
number of targets. Follow the columns of the likelihood table in `update`
to see how one measurement's mass is divided among components and clutter.
See [Vo and Ma (2006)](https://doi.org/10.1109/TSP.2006.881190).

[GM-CPHD](../rfs_filters/filters/gm_cphd.py) also maintains probabilities for
each possible target count. `cardinality_update` sums over possible subsets
of target-generated measurements, using a forward and backward calculation
in log space. After [mixture reduction](../rfs_filters/util/mixture.py),
`match_count` restores the expected total mass. Extraction selects the
strongest available peaks up to the most probable count. The count cap is
10 by default and 100 in the nuScenes runner. See
[Vo, Vo and Cantoni (2007)](https://doi.org/10.1109/TSP.2007.894241).

Both filters return `track_id=None`. A component weight represents expected
target count and can exceed one. The [nuScenes output adapter](../nuScenes/README.md#how-a-sample-becomes-a-tracking-record)
adds IDs separately.

## Detected and undetected targets

PMB and PMBM use a Poisson intensity for targets that have never been
detected. Each previously detected target has a Bernoulli existence
probability, returned as its weight. Their [shared local calculations](../rfs_filters/util/bernoulli.py)
score a miss or a hit for an existing track, and a first detection or
clutter for each unused observation.

- [PMB](../rfs_filters/filters/pmb.py) uses
  [belief propagation](https://arxiv.org/abs/1209.6299) to approximate
  association probabilities. Its `tomb` method combines alternatives into
  a single Bernoulli per track. Check `tracker.converged` after a step.
  See [Williams on marginal multi-Bernoulli filters](https://arxiv.org/abs/1203.2995).
- [PMBM](../rfs_filters/filters/pmbm.py) keeps a weighted set of alternative
  global histories. `children` ranks assignments for one parent. `update`
  merges those streams to find the best children across parents. `prune`
  drops weak tracks and combines equivalent survivors. The highest-weight
  history supplies the reported tracks. See
  [García-Fernández et al.](https://arxiv.org/abs/1703.04264).
- **GNN-PMB** uses that same PMBM recursion with `max_hypotheses=1`.
  It keeps the undetected intensity and existence probabilities even though
  only one assignment history survives. Plain GNN uses track counters instead.

## Moving from the original scripts

The [last revision before restructuring](https://github.com/BaiLiping/RFS_Filters/tree/51c2ba97fbc2a855f363089aff9ec24f2a5009fb)
preserves the original scripts. The new package changes imports, configuration
and some numerical results.

| Earlier code | Current entry point |
| --- | --- |
| Per-filter demos in `simulation/` and comparison scripts | [rfs-simulate](../simulation/README.md) or [run_trial](../simulation/experiment.py) |
| Per-class launchers in `nuScenes/run_*_tracker*.py` | [rfs-nuscenes](../nuScenes/README.md) or [track](../nuScenes/tracking.py) |
| Filter copies in each workflow | One [filter directory](../rfs_filters/filters/) and two sets of experiment settings |
| PMBMGNN variants | `gnn-pmb`, also accepted as `pmbmgnn` |
| nuScenes SPA copy of PMB | `pmb`, also accepted as `spa` |
| Repeated `util.py`, `gospa.py` and compiled Murty extensions | [Shared support code](../rfs_filters/util/) with SciPy assignment |

The unfinished extended-object particle prototype under `simulation/SPA`,
experimental radar and dataset-specific runner variants, historical rendering
scripts and saved results remain in Git history. The `spa` alias runs the
point-target PMB filter.

Several corrections affect comparisons with old plots. Simulated acceleration
now drives position and velocity jointly, and backward propagation keeps
velocities consistent through the encounter. Gating preserves the original
detection indices. GOSPA clips distance before raising it to the chosen
power. The nuScenes runner uses actual sample intervals, class-specific
settings and a single documented output format. For reproducible comparisons,
record the revision, detector or seed, and configuration together.
