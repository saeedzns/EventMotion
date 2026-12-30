# Research protocol

| | |
|---|---|
| Version | 2.0 (corrected repetition; see Section 11) |
| Freeze date | 2026-12-30 (UTC) |
| Frozen files | `configs/benchmark.yaml`, `configs/models_frozen.json`, `data/manifests/sequences.json`, `src/`, `experiments/run_benchmark.py`, `experiments/evaluate_flow.py`, `experiments/profile_compute.py` |
| Freeze commit | recorded in [`results/frozen/manifest.json`](../results/frozen/manifest.json) and in the amendment log below |

At the time of the first freeze, **no estimator had been run on any test sequence**. Only durations, event rates, reference speed statistics and clock lags of the test
sequences had been computed, because the cropping rule needs them.

## 1. Question and scope

> Can uncertainty-aware adaptive visual-inertial sensor fusion improve egomotion estimation under unreliable event-based visual conditions while maintaining competitive latency and computational efficiency?

Secondary questions: (1) representations versus accuracy and cost; (2) conditions in which event vision is unreliable; (3) whether reliability can be estimated from observable
quantities; (4) adaptive versus fixed visual noise; (5) lower event density and update rate; (6) failure conditions; (7) whether the system recognises unreliable estimates.

No methodological novelty is claimed (`research_gap.md`).

## 2. Models

| Model | Definition |
|---|---|
| M0 | inertial propagation only (settings of M3) |
| M1 | event-only camera motion filter; velocity is scale-aligned to the reference before scoring because its scale is arbitrary, so it is **not** comparable with metric models |
| M2 | error-state filter with fixed visual noise |
| M3 | M2 plus a 99 % innovation gate with lock-out recovery |
| M4 | M3 plus noise scaling from five observable indicators (the proposed configuration) |
| M5 | M4 that skips updates while its predicted velocity uncertainty is small (exploratory) |
| IAE | M3 plus innovation-based noise adaptation (classical comparator) |

## 3. Data partition

* Development: `indoor_flying1`, `indoor_flying4` (tuning), `outdoor_day2` (inspection of the car domain only).
* **Primary test**: `indoor_flying2`, `indoor_flying3`. The hexacopter domain is the primary scope.
* **Stress test**: `outdoor_day1`, `outdoor_night1`, `outdoor_night2`, `outdoor_night3`. On development data every fusion model lost metric scale on the car (long phases of nearly
  constant velocity), so failure is *expected*; the test shows whether it generalises. Settings are those of the hexacopter except the declared scene-distance prior (0.15 instead of 0.7 1/m).
* **Synthetic confirmatory stratum**: 12 randomised recordings (seeds 101 to 112), never generated before freezing.

## 4. Tuning (completed before the freeze, development data only)

`experiments/tune.py`. Every model received the same 120 random draws of the noise settings and kept its own best; M4 drew its adaptation strength inside the same
budget. Each draw was scored on both development recordings under six conditions: three nominal window phases, 25 % event density, 5 Hz/pixel noise, and
intermittent degradation (perturbation seeds 10 to 12, not used in the evaluation). Objective: mean log normalised velocity RMSE, capped at 10. Logs: `results/exploratory/`.
Indicator references are development medians and use no ground truth.

## 5. Outcomes

* **Primary metric:** RMSE of camera-frame linear velocity after a 2 s warm-up, normalised by the RMS reference speed and capped at 10 (also the value for diverged runs). It needs no trajectory alignment.
* Secondary: availability (share of time with error below the RMS speed), failure (availability below 0.5, or divergence), relative pose error over 1 s and 5 s, absolute
  trajectory error, velocity direction error, rotation drift, NEES, NIS, coverage and calibration error (mean absolute deviation from the 50, 80, 90 and 95 % levels; diverged runs count as coverage 0), recovery time (time after an outage until the error stays below 25 % of
  the RMS speed for 0.2 s, censored at the outage period, which is also the value for diverged runs), flow end-point, angular and outlier errors, latency, throughput, CPU use, memory.
* Position metrics are secondary: position is unobservable for a velocity-aiding system and drifts by construction.

## 6. Hypotheses

| Id | Statement | Data | Status |
|---|---|---|---|
| **H1** | M4 has lower normalised velocity RMSE than M3 in the nominal condition | hexacopter test | primary |
| H1s | same, nominal synthetic | synthetic | secondary |
| H2 | M4 beats M3 under intermittent degradation (`burst`) | hexacopter (descriptive), synthetic (tested) | secondary |
| H3 | M3 beats M2 in the nominal condition | synthetic (tested), hexacopter (descriptive) | secondary |
| H4 | M4 recovers faster than M3 after 1 s outages | synthetic (tested), hexacopter (descriptive) | secondary |
| H5 | M4 has a smaller calibration error than M3 | synthetic (tested), hexacopter (descriptive) | secondary |
| H6 | the covariance multiplier correlates positively with actual flow error | hexacopter test | secondary |
| H7 | M3 beats M0 | synthetic (tested), hexacopter (descriptive) | secondary |

**Decision rule for H1.** *Supported* only if, on **both** primary test recordings, the 95 % interval of the paired log ratio log(M4/M3) lies below zero and the mean reduction is at least 5 %.
*Contradicted* if both intervals lie above zero. Otherwise *not supported / inconclusive*. Two recordings do not support a population-level significance statement and none will be made.

## 7. Statistics

* Unit of analysis: the sequence. Three replicates (window phase r/3, perturbation seed r) are averaged in the log domain within a sequence first; they are not independent samples.
* Real data: per-sequence 95 % intervals from a paired block bootstrap (5 s blocks, 5000 resamples, seed 0) of the mean squared velocity error; both models share resampled blocks.
* Synthetic data: exact two-sided sign-flip permutation test over 12 sequences on the paired log ratio (paired difference for H5, H4), with bootstrap intervals over sequences and Cohen's d_z.
* Holm correction over the synthetic secondary tests (H1s, H2, H3, H4, H5, H7), family-wise level 0.05.
* H6: Spearman correlation per sequence with a 5 s block bootstrap interval.
* All sequences and all negative results are reported. Everything outside the table in Section 6 is descriptive or exploratory.

## 8. Conditions

Complete machine-readable list: `configs/benchmark.yaml`. A nominal; B event density; C noise, jitter and intermittent degradation; D visual conditions (real night drives, synthetic textures); E outages; F inertial
degradation; G clock offset; H windows, update rate and computing cost; I cross-sequence (the test design itself). Experiment J (cross-dataset) cannot be run because the other datasets were unavailable.

Ablations are limited to the pre-declared list: adaptation strength (including zero, which equals M3 with M4's noise settings), leave-one-indicator-out, removal of the gate, and front-end replacement.

## 9. Exclusions and failures

No run is excluded because of its result. Software errors are recorded as failures with their message. Diverged runs keep the capped value. A run may be repeated only after a documented software defect, for all models alike.

## 10. Changes made during development (before the freeze)

* Diverged runs had been averaged over their surviving part; they now count as failures.
* A plane prior with reversion replaced a random walk that allowed the scale to run away.
* The first tuning pass scored each setting once and tuned process noise with M3 only. Its ranking was dominated by sensitivity to the window phase, so replicates and equal budgets were
  introduced. The preferred front end changed from voxel-grid to count-image Lucas-Kanade.
* A rehearsal of the full plan on `indoor_flying4` showed that gated filters tuned on clean data failed badly under degradation. Degraded development conditions were added to the
  objective, the gate's lock-out recovery was redesigned (five variants compared on development data and synthetic upsets), and inertial gaps are bridged by a recent mean.

* The two best front ends of the first stage went through the second stage, and the one with the better M3 score is used for all models. Version 1 selected count images (50 ms), version 2 time surfaces (80 ms).

## 11. Amendments

| Date | Version | Change | Reason | Affects confirmatory status? |
|---|---|---|---|---|
| 2026-12-30 | 1.1 | `profile_compute.py` starts at rest and uses 40 s instead of 20 s; aborts if a filter diverges | the first version started in mid-flight although the filter assumes zero initial velocity, so two filters broke down and their time was meaningless | no: timing only, no accuracy result changed |
| 2026-12-30 | **2.0** | Flow from count images is now assigned to the interval between the two window centres it was tracked over, instead of the later window (25 ms error). Freeze 1 is invalid and archived in `results/superseded/v1`. Tuning is repeated on development data with the unchanged procedure; plan, hypotheses, decision rule and analysis stay the same | defect found in the final audit; confirmed on development and synthetic data only | **yes**: the correction was made after the results of version 1 were known. The evaluation is a corrected repetition, not an untouched first test. The only freedom used was the correction itself. Repeating the tuning procedure selected time surfaces with 80 ms windows (M3 score -0.545, against -0.399 for voxel grids, the other finalist). The window and front-end comparisons were adjusted so that they again contain the alternatives to the selected method |
| 2026-12-30 | 2.1 | `analyse.py` uses the 5 s blocks common to all replicates | in one condition (`window_count_15k`, indoor flying 3), one replicate ended just before the last block was complete, which stopped the script before any result was shown | no: one block of a descriptive comparison |

Exploratory analysis outside the confirmatory plan: `experiments/posthoc_factorial.py` (`results/exploratory/posthoc_factorial.csv`) separates noise settings from adaptation. It was designed after the results of version 1 were known and before those of version 2.
