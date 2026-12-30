# Architecture

![System overview](../figures/architecture.svg)

```
events ─> window ─> representation ─> flow constraints ─> planar-motion fit ─> (R, z), indicators ─┐
IMU ───> propagation (1 kHz) ──────────────────────────────────────────> predicted state ─────────┴─> gate / gamma ─> update ─> state, covariance
reference poses, depth ─> evaluation only
```

| Package | Responsibility | Key interface |
|---|---|---|
| `datasets` | MVSEC bag reader (no ROS needed), calibration, synthetic generator | `Sequence` |
| `events` | validation, windows, filters, representations, perturbations | `Events`, `window_edges` |
| `geometry` | camera models, SO(3), planar motion | `Camera`, `fit_planar_flow` |
| `optical_flow` | plane fitting, Lucas-Kanade, complete front end | `run_frontend -> VisualMeasurements` |
| `imu` | preprocessing, propagation, transition matrix, process noise | `propagate_state` |
| `estimation` | event-only model M1 | `run_visual_only` |
| `fusion` | error-state filter, model registry | `run_model(name, ...) -> Trajectory` |
| `uncertainty` | indicators to variance multiplier | `qualities`, `covariance_multiplier` |
| `evaluation` | benchmark harness, metrics, statistics | `run_estimator`, `evaluate` |
| `reporting` | read frozen results, headline numbers, visual style | `Frozen`, `headline` |
| `utilities` | configuration, hashing, environment record | `config_hash` |

## Design decisions

* **One front end, many estimators.** All models receive byte-identical visual measurements, so differences come from fusion alone.
* **One switch per model step.** M2 to M3 adds the gate, M3 to M4 adds adaptation. The registry in `fusion/models.py` is the only place where models differ.
* **Compression.** A window with hundreds of constraints becomes 8 rows by QR, which keeps the filter cost constant.
* **Causality.** Windows are processed in order and never look ahead. Output for a window refers to its centre and is available after its end.
* **Reference data barrier.** `run_model` has no reference argument. Reference poses enter only `evaluate`.
* **Hot loops** use numba; everything else is NumPy. No GPU is needed or used.

## Data flow of an experiment

`configs/benchmark.yaml` + `configs/models_frozen.json` → `experiments/run_benchmark.py` (one JSON per job, resumable) → `experiments/analyse.py` (statistics, checksums) →
`results/frozen/` → figures, dashboard, report, README.

## Alternatives considered

A learned flow network was not used: it would add training data and compute questions without changing the comparison of fusion strategies. A full visual-inertial odometry system with feature tracks and a map
would be more accurate; the velocity-aiding design was chosen because it isolates measurement weighting.
