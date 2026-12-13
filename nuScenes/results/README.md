# nuScenes tracking results

[Tracking workflow](../README.md) · [Run the mini evaluation](../README.md#run-on-nuscenes-mini) ·
[Visual analysis](https://bailiping.com/multitarget-tracking/) · [All filters](../../README.md#read-a-filter)

The original experiment covered seven classes across the full validation split.
You can repeat the smaller experiment with the current filters on two scenes.

**AMOTA** averages tracking accuracy over recall levels. Higher is better.
**AMOTP** measures the average position error in metres across recall levels.
Lower is better. An **ID switch** occurs when a matched target changes track ID.

## Full validation

**0.761 AMOTA · 0.562 m AMOTP · 78.5% recall · 602 ID switches**

The [saved evaluation log](https://bailiping.com/multitarget-tracking/assets/validation-results.txt)
covers 6,019 samples from the `v1.0-trainval` validation split on October 12,
2022. The exact detector checkpoint and complete tracker settings are unknown.
This score belongs to the original experiment. It has not been reproduced with
the current implementation.

<picture>
  <source media="(max-width: 950px)" srcset="val-compact.svg">
  <img alt="Tracking accuracy and position error by class on the full validation split" src="val.svg">
</picture>

| Class | AMOTA ↑ | AMOTP (m) ↓ | Recall ↑ | ID switches ↓ |
| --- | ---: | ---: | ---: | ---: |
| Bus | 0.873 | 0.523 | 0.855 | 9 |
| Car | 0.861 | 0.339 | 0.852 | 420 |
| Pedestrian | 0.831 | 0.414 | 0.869 | 131 |
| Motorcycle | 0.823 | 0.532 | 0.869 | 10 |
| Truck | 0.739 | 0.528 | 0.775 | 28 |
| Bicycle | 0.674 | 0.663 | 0.660 | 2 |
| Trailer | 0.529 | 0.936 | 0.617 | 2 |
| **Overall** | **0.761** | **0.562** | **0.785** | **602** |

Cars had the lowest mean position error, yet accounted for 420 of 602 ID
switches. Cars also had the most ground-truth observations. Raw switch counts
depend on how often each class appears.

[Download the full validation table](val.csv) to inspect all 17 reported metrics.
The values retain the precision of the archived log. Run
`python nuScenes/results/plot.py` from the repository root to regenerate the
wide and compact charts from this CSV. Both versions use scales of 0 to 1
for AMOTA and 0 to 1 m for AMOTP.
For the metric definitions, see the [official nuScenes tracking protocol](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md#evaluation-metrics).

## Mini validation

[Download the eight-filter comparison](mini_val.csv) ·
[Reproduce these runs](../README.md#run-on-nuscenes-mini)

The reference runs use **Megvii detections** on scenes 0103 and 0916 from
`v1.0-mini`. The table shows how each filter handles the same 81 samples.
PMBM recorded the highest AMOTA on these two scenes. GNN had the fewest
ID switches. The subset has no evaluable trailers, and is too small to
establish a ranking for the full dataset.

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

The file hash and dependency versions are listed in the [run instructions](../README.md#reference-run-on-mini_val).
Each output box contributes to the submitted count before the evaluator
applies its own filters. The [v1.1 experiment archive](https://github.com/BaiLiping/RFS_Filters/releases/download/v1.1/rfs_filters-1.1-experiments.zip)
contains the same mini validation metrics and the simulation CSVs.

## Tracking through a crossing

The original archive includes examples of tracks passing close together.
Watch the box positions and track markers as the objects separate. The
animation illustrates the association problem independently of the two
quantitative evaluations above.

<a href="https://bailiping.com/multitarget-tracking/#sequences"><img src="https://bailiping.com/multitarget-tracking/assets/playback/figure-06-2x.gif" alt="Archived bird's-eye view of a nuScenes crossing, played at twice the recorded speed" width="510"></a>

[Explore occlusion, crossings and classification changes in the sequence viewer](https://bailiping.com/multitarget-tracking/#sequences).
