# Verification and validation

*Verification* asks whether the equations are implemented correctly. *Validation* asks whether they describe real data. Only the second needs recordings.

## Verification (automated, `pytest`)

| Area | Evidence | File |
|---|---|---|
| Rotations, camera models, planar flow | closed forms, inverses, finite differences | `tests/test_geometry.py` |
| Event windows, filters, representations, perturbations | conservation, ordering, counts | `tests/test_events.py` |
| Flow estimators | ideal edges, synthetic scenes with known flow, time stamp of the measurement under changing rotation | `tests/test_flow.py` |
| State transition and measurement Jacobians | central differences | `tests/test_estimation.py` |
| Kalman update | scalar closed form, information form, symmetry, positive definiteness, consider states | `tests/test_estimation.py` |
| Adaptation | reference point, monotonicity, bounds, `beta = 0` equals M3 | `tests/test_estimation.py` |
| Behaviour | static camera, rotation only, constant velocity, outages, bias, inertial upset, gaps | `tests/test_estimation.py` |
| Metrics and statistics | hand-computed cases, false-positive simulation, divergence counted as failure | `tests/test_metrics.py`, `tests/test_statistics.py` |
| Dataset code | bag parsing, calibration, manifest schema | `tests/test_datasets.py` |
| Reproducibility | fixed-seed equality, checksums, configuration hashes, README numbers | `tests/test_reproducibility.py` |
| Dashboard | every page renders, model selection, missing results | `tests/test_dashboard.py` |

## Validation on real data

* **Clock and frames.** The gyroscope rotated by the calibration matches the reference angular rate with a residual below 2 % of its variance on every recording except `outdoor_night1` (23.5 %). This checks
  extrinsics, axis conventions and synchronisation without any estimator.
* **Flow.** Compared with flow computed from lidar depth and reference motion (`results/frozen/flow_summary.csv`).
* **Velocity.** Compared with differentiated motion-capture poses (`results/frozen/runs.csv`).

## Defects found and how

| Defect | Found by | Consequence |
|---|---|---|
| Voxel flow 18 % too slow | synthetic flow test | correct bin-centroid separation |
| Diverged runs averaged over their surviving part | inspection of implausibly good means | divergence now counts as failure, tested |
| Gate locks out permanently | outage and upset tests | recovery logic |
| Recovery corrupts biases | stricter test and rehearsal on development data | bounded influence and consider update |
| Scale collapse of the plane state | long real recording | Gauss-Markov prior |
| Held IMU sample across gaps | rehearsal of the full plan | bridge with recent mean |
| Tuning winner dominated by window phase | repeated scoring | replicates and equal budgets |
| **Count-image flow applied 25 ms late** (after freeze 1) | final audit, while writing the method section | freeze 1 invalidated; new test with changing rotation rate; new tuning and freeze 2 |
| Filter timing from a mid-flight start (after freeze 1) | implausible update counts | repeated from rest; diverged timings now raise an error |

The first seven were corrected before the protocol was frozen. The last two were found afterwards and are recorded in the amendment log. The timing defect had survived because every earlier flow test used constant
velocity, which cannot reveal a wrong time stamp.

## Not verified

* No independent person has reviewed the code or derivations.
* Results were not compared with a published implementation on identical data.
