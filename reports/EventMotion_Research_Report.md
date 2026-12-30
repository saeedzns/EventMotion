# EventMotion: Uncertainty-Aware Event-Based Egomotion Estimation and Adaptive Visual-Inertial Sensor Fusion Under Resource Constraints

Saeed Zohoorian. Research report, version 2.0, December 2026. Not peer reviewed. Prepared with an AI assistant; see [Section 19](#reproducibility).

## 1. Abstract

Event cameras report brightness changes with high temporal resolution, but their usefulness for motion estimation varies with motion, texture and noise. We examine whether a filter that scales its visual measurement
noise by observable quality indicators estimates velocity better than an equally tuned filter with fixed noise and an outlier gate. An error-state Kalman filter fuses inertial data with a compact planar-flow
measurement obtained from events. On two real hexacopter recordings the adaptive filter changed velocity error by <!--h1_change_indoor_flying2-->-30 %<!--/--> and <!--h1_change_indoor_flying3-->+17 %<!--/-->. Both 95 % intervals include zero, so the primary hypothesis is
not supported. On 12 synthetic recordings its error was about twice as large (<!--H1s_change-->+105 %<!--/-->, adjusted p = <!--H1s_p_holm-->0.004<!--/-->), and it was strongly overconfident. An exploratory factorial analysis shows that adaptation barely
affects accuracy under normal conditions and mainly limits damage when measurements degrade intermittently or base noise is set too low. Nearly all fusion filters lost metric scale on car recordings. Processing needed <!--real_time_factor-->0.14<!--/--> s per
second of data on one CPU thread. The evaluation plan was fixed in advance; a timing error found after the first evaluation required a complete repetition, which is documented.

## 2. Introduction

A robot must know its own motion. Conventional cameras blur during fast motion and fail in extreme light; event cameras avoid both by reporting asynchronous changes of brightness [gallego2022survey]. The price is a signal that depends on motion
and texture: a camera at rest sees almost nothing. Fusing events with an inertial sensor covers such gaps, and it makes metric scale observable, which a single camera cannot provide.

Fusion needs a noise model. If the assumed noise of a poor visual measurement is too small, the filter follows it confidently in the wrong direction. This report studies one remedy, measurement noise that adapts to
observable quality, and compares it with simpler alternatives under equal conditions.

**Contributions.** (1) A pre-registered, fully reproducible comparison of six estimators on identical event measurements. (2) Controlled degradation of real recordings. (3) Joint reporting of accuracy, calibration and computing
cost. (4) A documented negative result with an exploratory diagnosis. No methodological novelty is claimed.

## 3. Research motivation

Three practical questions motivate the work. Can a system tell from its own measurements that vision is unreliable? Does it benefit from acting on that knowledge? Is the benefit worth the computation on a small platform?
Improvements from adaptive weighting are commonly reported for complete systems, where the effect of weighting is hard to separate from other parts. We therefore change one switch at a time.

## 4. Related work

**Event-based flow.** Local plane fits to event timestamps give the flow component along the edge normal [benosman2014flow]; comparisons of local methods exist [rueckauer2016flow]. Contrast maximisation aligns events along
candidate motions [gallego2018cmax], and learned methods include EV-FlowNet [zhu2018evflownet] and E-RAFT [gehrig2021eraft]. We use classical Lucas-Kanade patch tracking on event images.

**Event-inertial estimation.** Filter-based [zhu2017evio] and optimisation-based [rebecq2017evio] odometry were followed by systems that add frames, lines or stereo [vidal2018ultimate, guan2024plevio, niu2025esvo2]. Closest to our
observation model are methods that estimate velocity directly from events and inertial data [xu2024tight, lu2024velometer].

**Adaptive filtering.** Innovation-based noise estimation is classical [mehra1970, mohamed1999adaptive]. Quality-dependent visual covariance has been proposed for frame cameras [asil2025adaptive], and reliability weighting for
event-inertial systems [pledvins2026, maevio2025]. The mechanism examined here is thus not new. The review was a scoping review based largely on abstracts ([details](../docs/literature_review.md)).

## 5. Research questions and hypotheses

The primary question is whether uncertainty-aware adaptive fusion improves egomotion estimation under unreliable event-based vision while keeping latency and efficiency competitive. The hypotheses were fixed in advance:

| Id | Hypothesis | Data | Outcome |
|---|---|---|---|
| **H1** (primary) | M4 has lower velocity error than M3 | real hexacopter | **<!--h1_verdict-->not supported (inconclusive)<!--/-->** |
| H1s | the same | synthetic | opposite: M4 worse |
| H2 | M4 is better than M3 under intermittent degradation | synthetic test, real descriptive | synthetic: not supported; real: lower error on both |
| H3 | the gate (M3) improves on M2 | synthetic | supported |
| H4 | M4 recovers faster from 1 s outages | synthetic | opposite |
| H5 | M4 is better calibrated | synthetic | opposite |
| H6 | the multiplier correlates with actual flow error | real | supported, weak to moderate |
| H7 | fusion (M3) improves on inertial propagation (M0) | synthetic | supported |

## 6. Mathematical foundations

Full derivations with worked examples: [`docs/mathematical_foundations.md`](../docs/mathematical_foundations.md).

**Motion field.** Let the camera move with linear velocity *v* and angular velocity *ω*, both in its own frame, and let the scene be a plane *m·X = 1* with scaled normal *m* (inverse distance). A scene point then moves as
*dX/dt = G X* with

$$ G = -\left([\omega]_\times + v\,m^\top\right). $$

The image motion depends on *G* up to a multiple of the identity, which leaves eight parameters *θ*. Every flow constraint is linear in *θ*. Only the product *v m*ᵀ is visible, so vision alone cannot separate speed from distance.

**Compression.** All inlier constraints of one window are reduced by QR factorisation to eight rows *(R_v, z)* without loss of information.

**Filter.** The state contains position, velocity, attitude, accelerometer and gyroscope bias, and the plane *m*; its error has 18 dimensions [sola2017quaternion]. The innovation and its normalised square are

$$ r = \frac{z - R_v\,\theta(\hat x)}{\sigma\sqrt{\gamma}}, \qquad \mathrm{NIS} = r^\top (H P H^\top + I)^{-1} r . $$

**Observability.** Metric scale enters only through measured acceleration. At constant velocity it is unobservable, whatever noise is assumed.

## 7. Datasets

**MVSEC** [zhu2018mvsec] provides a DAVIS 346 event camera (346 × 260 pixels) with inertial sensor, motion-capture or lidar-based reference poses and lidar depth.

| Role | Recordings |
|---|---|
| Development | indoor flying 1 and 4 (hexacopter), outdoor day 2 (car) |
| Primary test | indoor flying 2 (76 s) and 3 (88 s) |
| Stress test | outdoor day 1, night 1, night 2, night 3 (first 100 s each) |

The reference poses lag the inertial data by about 60 ms indoors. The lag was estimated once per recording from angular rates and is corrected for scoring only; estimators never receive it. For outdoor night 1 the estimate is unreliable.

**Synthetic data.** Twelve recordings of 12 s show a randomly textured plane with random distance, motion amplitude and sensor noise. They were generated only after the first freeze and are always reported separately.

**Not evaluated.** DSEC and the DAVIS240C dataset were unreachable during the project. The planned cross-dataset experiment is therefore incomplete.

## 8. Methodology

![System overview](../figures/architecture.png)

1. **Events** are validated and grouped into 80 ms windows.
2. **Flow.** Each window yields a time surface, an image of how recently every pixel fired. Image patches are tracked between consecutive surfaces. Voxel grids, count images and plane fitting are the alternatives.
3. **Planar motion.** A robust fit gives *θ*, an inlier set and quality indicators.
4. **Inertial propagation** runs at 1 kHz with bias states. Gaps in the data are bridged with a recent mean.
5. **Update.** The filter is updated once per window, at the middle of the interval that the flow covers.

![Event representations](../figures/representations.png)

*Count image, time surface and voxel grid for slow and fast motion (development recording).*

## 9. Baseline models

| Model | Definition |
|---|---|
| M0 | inertial propagation only |
| M1 | event-only motion filter; velocity is scaled to the reference before scoring, so it is not comparable with metric models |
| M2 | fusion with fixed visual noise |
| M3 | M2 plus a 99 % gate on the NIS, with recovery from lock-out |
| IAE | M3 plus innovation-based noise adaptation over 25 windows |
| M5 | M4 that skips updates while its predicted uncertainty is small (exploratory) |

**Equal tuning.** Each fusion model received the same 120 random draws of noise settings, scored on two development recordings under six conditions including degradation. Each model kept its own best draw. This is fair in effort, but it
means that M3 and M4 differ in settings as well as in adaptation. Section 14 returns to this.

## 10. Proposed adaptive fusion mechanism

M4 multiplies the visual variance of window *k* by

$$ \gamma_k = \mathrm{clip}\Big(\prod_i q_{i,k}^{-2\beta},\; 0.1,\; 100\Big). $$

The factors *q* compare five indicators with their development medians: number of constraints, fit residual, inlier ratio, image coverage and temporal change of flow. None uses reference data. *β* = 0.5 was tuned within the same budget. With *β* = 0,
M4 equals M3 with the noise settings of M4.

## 11. Experimental protocol

The [protocol](../docs/research_protocol.md), evaluation plan and settings were first committed (`ab4c6ba`) before any estimator ran on a test recording. The primary outcome is camera-frame velocity RMSE after a 2 s warm-up, divided
by the RMS speed and capped at 10. H1 counts as supported only if, on both recordings, the interval of the log ratio lies below zero and the reduction is at least 5 %.

Each recording was processed three times with shifted windows and different perturbation seeds. The plan covers event density, noise, jitter, intermittent degradation, visual outages, inertial faults, clock offsets, window lengths, texture and ablations:
<!--runs-->1,698<!--/--> estimator runs, no software errors, no exclusions.

**Repeated evaluation.** After the first evaluation, an audit found that flow from count images, the front end then in use, was assigned to a time 25 ms too late. The first results were withdrawn and archived. We corrected the time stamp, added a test, and
repeated tuning and evaluation with the same procedure, plan, hypotheses and decision rule. The tuning now selected time surfaces with 80 ms windows. The settings were again committed (`12a9d20`) before the repetition. Because the first results were known,
the repetition is a corrected evaluation and not an untouched first test. H1 was not supported in either evaluation. In the first one, M4 had 75 % and 11 % lower error on the two recordings, H2 was significant against M4, and H3 was not supported. The dependence of
these secondary outcomes on front end and tuning is itself a result.

Two smaller amendments concern the timing measurement (now started from rest) and a script that handled a missing last block incorrectly.

## 12. Results

### 12.1 Optical flow

<!--table:flow-->

| Front end | sequence | events | mean error (px/s) | median error (px/s) | median relative error | outliers | angular error (deg) |
| :-- | :-- | :-- | --: | --: | --: | --: | --: |
| LK on time surfaces (selected) | indoor flying 2 | all | 14.13 | 10.93 | 0.15 | 0.18 | 4.56 |
| LK on voxel grids | indoor flying 2 | all | 16.47 | 13.19 | 0.16 | 0.21 | 4.73 |
| LK on count images | indoor flying 2 | all | 22.76 | 17.42 | 0.20 | 0.32 | 6.13 |
| Plane fitting (normal flow) | indoor flying 2 | all | 17.62 | 10.53 | 0.17 | 0.34 | n/a |
| LK on time surfaces (selected) | indoor flying 3 | all | 11.77 | 9.18 | 0.18 | 0.23 | 5.94 |
| LK on voxel grids | indoor flying 3 | all | 16.07 | 11.81 | 0.22 | 0.34 | 7.13 |
| LK on count images | indoor flying 3 | all | 27.69 | 17.85 | 0.32 | 0.51 | 10.81 |
| Plane fitting (normal flow) | indoor flying 3 | all | 16.75 | 9.72 | 0.22 | 0.40 | n/a |
| LK on time surfaces (selected) | indoor flying 2 | 10 % kept | 56.78 | 41.94 | 0.69 | 0.76 | 23.48 |
| LK on time surfaces (selected) | indoor flying 2 | +5 Hz/px noise | 21.29 | 14.20 | 0.18 | 0.31 | 5.77 |
| LK on time surfaces (selected) | indoor flying 2 | 5 ms jitter | 14.10 | 11.09 | 0.15 | 0.19 | 4.71 |
| LK on time surfaces (selected) | indoor flying 3 | 10 % kept | 51.72 | 40.45 | 0.89 | 0.83 | 31.43 |
| LK on time surfaces (selected) | indoor flying 3 | +5 Hz/px noise | 21.73 | 13.96 | 0.25 | 0.42 | 8.46 |
| LK on time surfaces (selected) | indoor flying 3 | 5 ms jitter | 11.80 | 9.16 | 0.19 | 0.24 | 6.16 |

<!--/table-->

With all events, the median error is 15 to 32 % of the reference speed. Time surfaces, selected on development data, also gave the most accurate dense flow on the test recordings. Keeping only 10 % of the events destroys the flow estimate.

![Flow accuracy](../figures/flow_accuracy.png)

### 12.2 Velocity in the nominal condition

![Velocity error per recording](../figures/per_sequence_error.png)

Geometric mean of the normalised error over replicates (and over the 12 recordings in the synthetic column):

<!--table:nominal-->

| Model | indoor flying 2 | indoor flying 3 | synthetic (12) |
| :-- | --: | --: | --: |
| M0 inertial only | 10.00 | 10.00 | 7.03 |
| M1 event only (scale-aligned) | 1.01 | 0.43 | 0.58 |
| M2 fixed noise | 1.23 | 0.72 | 0.24 |
| M3 fixed noise + gate | 0.59 | 0.27 | 0.20 |
| M4 adaptive | 0.41 | 0.32 | 0.41 |
| IAE innovation-adaptive | 1.12 | 1.01 | 0.25 |
| M5 adaptive, triggered | 0.60 | 0.28 | 0.45 |

<!--/table-->

The gate is the most important step on real data: M3 has less than half the error of M2. M3 and M4 are close, with a different order on the two recordings. On indoor flying 2, all filters have their largest error in the last seconds of the flight. Without its last 5 s block, M3 and M4 differ by only 2 %.
IAE lost track in one of three replicates on indoor flying 3, which dominates its mean. On synthetic data M4 is the worst fusion filter: on a few recordings its error reaches the size of the motion.
Position and direction errors:

<!--table:details-->

| Sequence | model | velocity RMSE (m/s) | availability | direction error (deg) | RPE 1 s (m) | RPE 5 s (m) | ATE (m) | rotation drift (deg/min) |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |
| indoor flying 2 | IAE | 0.58 | 0.91 | 5.04 | 0.57 | 1.82 | 1.99 | 9.59 |
| indoor flying 2 | M0 | 19.68 | 0.07 | 75.39 | 20.47 | 99.22 | 386.36 | 0.15 |
| indoor flying 2 | M1 | 0.52 | 0.58 | 8.77 | 0.55 | 2.11 | 1.77 | 43.51 |
| indoor flying 2 | M2 | 0.63 | 0.80 | 6.14 | 0.95 | 1.97 | 2.50 | 10.93 |
| indoor flying 2 | M3 | 0.30 | 0.94 | 5.10 | 0.32 | 0.88 | 0.96 | 9.49 |
| indoor flying 2 | M4 | 0.21 | 0.96 | 4.49 | 0.19 | 0.66 | 0.85 | 11.20 |
| indoor flying 2 | M5 | 0.31 | 0.94 | 4.93 | 0.29 | 0.91 | 1.16 | 18.26 |
| indoor flying 3 | IAE | 18.41 | 0.66 | 46.99 | 20.34 | 78.83 | 255.25 | 17.32 |
| indoor flying 3 | M0 | 21.44 | 0.05 | 80.17 | 22.28 | 107.45 | 494.80 | 0.65 |
| indoor flying 3 | M1 | 0.27 | 0.98 | 6.58 | 0.27 | 0.99 | 1.35 | 31.32 |
| indoor flying 3 | M2 | 0.46 | 0.90 | 6.67 | 0.60 | 1.27 | 2.29 | 13.28 |
| indoor flying 3 | M3 | 0.17 | 0.99 | 4.89 | 0.17 | 0.37 | 0.53 | 18.46 |
| indoor flying 3 | M4 | 0.20 | 0.99 | 4.02 | 0.19 | 0.48 | 0.66 | 16.28 |
| indoor flying 3 | M5 | 0.18 | 1.00 | 4.52 | 0.18 | 0.45 | 0.52 | 14.10 |

<!--/table-->

![Trajectories](../figures/trajectories.png)

### 12.3 Robustness on real recordings

![Robustness](../figures/robustness.png)

Geometric mean over both recordings:

<!--table:sweep-->

| Condition | experiment | IAE | M0 | M2 | M3 | M4 |
| :-- | :-- | --: | --: | --: | --: | --: |
| nominal | A | 1.06 | 10.00 | 0.94 | 0.40 | 0.36 |
| density_0.05 | B | n/a | n/a | 0.51 | 10.00 | 5.81 |
| density_0.1 | B | n/a | n/a | 0.55 | 4.18 | 1.18 |
| density_0.25 | B | n/a | n/a | 0.77 | 0.47 | 0.52 |
| density_0.5 | B | n/a | n/a | 0.90 | 0.41 | 0.38 |
| burst | C | 1.06 | n/a | 0.88 | 3.80 | 1.25 |
| jitter_5ms | C | n/a | n/a | 0.92 | 0.41 | 0.40 |
| noise_1hz | C | n/a | n/a | 0.94 | 0.39 | 0.36 |
| noise_5hz | C | n/a | n/a | 0.92 | 0.38 | 0.37 |
| outage_0.5s | E | n/a | n/a | 0.95 | 0.41 | 0.35 |
| outage_1s | E | n/a | n/a | 0.97 | 0.43 | 0.35 |
| outage_2s | E | n/a | n/a | 2.75 | 0.38 | 0.35 |
| imu_acc_bias | F | n/a | 10.00 | 0.94 | 0.91 | 0.64 |
| imu_acc_noise | F | n/a | 10.00 | 3.81 | 10.00 | 10.00 |
| imu_drop | F | n/a | 10.00 | 0.98 | 0.62 | 0.70 |
| imu_gyr_bias | F | n/a | 10.00 | 0.95 | 0.43 | 0.39 |
| imu_gyr_noise | F | n/a | 10.00 | 1.50 | 0.62 | 1.38 |
| offset_+10ms | G | n/a | n/a | 0.94 | 0.38 | 0.35 |
| offset_+20ms | G | n/a | n/a | 0.94 | 0.38 | 0.32 |
| offset_+50ms | G | n/a | n/a | 0.93 | 0.48 | 0.40 |
| offset_+5ms | G | n/a | n/a | 0.94 | 0.39 | 0.35 |
| offset_-10ms | G | n/a | n/a | 0.94 | 0.41 | 0.38 |
| offset_-20ms | G | n/a | n/a | 0.94 | 0.42 | 0.38 |
| offset_-50ms | G | n/a | n/a | 0.94 | 0.43 | 0.33 |
| offset_-5ms | G | n/a | n/a | 0.94 | 0.39 | 0.35 |
| rate_half | H | n/a | n/a | 0.95 | 0.41 | 0.43 |
| rate_quarter | H | n/a | n/a | 0.93 | 0.49 | 1.06 |
| window_30ms | H | n/a | n/a | 0.93 | 0.76 | 0.36 |
| window_50ms | H | n/a | n/a | 0.99 | 0.36 | 0.32 |
| window_adaptive_15k | H | n/a | n/a | 1.24 | 0.55 | 0.40 |
| window_count_15k | H | n/a | n/a | 1.40 | 1.17 | 0.62 |
| fe_lk_count | front end | n/a | n/a | n/a | 0.46 | 0.56 |
| fe_lk_voxel | front end | n/a | n/a | n/a | 0.38 | 0.36 |
| fe_plane_fit | front end | n/a | n/a | n/a | 0.76 | 0.72 |

<!--/table-->

* **Moderate problems** (half the events, noise, jitter, clock offsets, outages up to 2 s, half the update rate) changed the errors of M3 and M4 little.
* **Severe thinning** to 10 % of the events or less broke M3 and M4, but not M2, whose large assumed noise and missing gate make it slow and robust.
* **Strong accelerometer noise** made M3 and M4 fail completely.
* **Intermittent degradation** was handled better by M4 (<!--mean_M4_hexacopter_burst-->1.25<!--/-->) than by M3 (<!--mean_M3_hexacopter_burst-->3.80<!--/-->), but M2 (<!--mean_M2_hexacopter_burst-->0.88<!--/-->) and IAE (<!--mean_IAE_hexacopter_burst-->1.06<!--/-->) were better still. All values are close to or above 1 and of little practical use.
* **Sensitivity.** Replicates that differ only in window phase and random seed can differ between 0.8 and a complete breakdown. Under stress, single runs say little.

![Outages](../figures/outage_recovery.png)

### 12.4 Synthetic conditions

<!--table:textures-->

| Condition | M2 | M3 | M4 | IAE |
| :-- | --: | --: | --: | --: |
| nominal | 0.24 | 0.20 | 0.41 | 0.25 |
| burst | 0.42 | 0.51 | 0.73 | 0.49 |
| outage_1s_short | 0.27 | 0.31 | 0.51 | n/a |
| texture_shapes | 0.28 | 0.23 | 0.30 | n/a |
| texture_repetitive | 5.22 | 0.76 | 2.00 | n/a |
| texture_stripes | 9.39 | 9.05 | 8.55 | n/a |

<!--/table-->

The gate helped most with repetitive texture, where patch tracking produces consistent wrong matches. Stripes make motion along the stripes invisible, and every filter failed.

### 12.5 Car recordings

<!--table:car-->

| Model | outdoor day 1 | outdoor night 1 | outdoor night 2 | outdoor night 3 |
| :-- | --: | --: | --: | --: |
| M0 inertial only | 10.00 | 2.80 | 10.00 | 10.00 |
| M1 event only (scale-aligned) | 0.97 | 0.93 | 0.88 | 0.86 |
| M2 fixed noise | 0.55 | 10.00 | 10.00 | 10.00 |
| M3 fixed noise + gate | 10.00 | 10.00 | 10.00 | 10.00 |
| M4 adaptive | 10.00 | 10.00 | 10.00 | 10.00 |
| IAE innovation-adaptive | 10.00 | 10.00 | 10.00 | 10.00 |
| M5 adaptive, triggered | 10.00 | 10.00 | 10.00 | 10.00 |

<!--/table-->

All fusion filters reached the cap on all four recordings, except M2 on outdoor day 1. Failure had been expected from development data, and the car was declared as a stress test.

## 13. Statistical analysis

Details: [statistical analysis report](Statistical_Analysis_Report.md).

**Primary hypothesis.**

<!--table:h1-->

| Recording | M3 | M4 | change | 95 % interval |
| :-- | :-- | :-- | :-- | :-- |
| indoor flying 2 | 0.59 | 0.41 | -30 % | -38 % to +8 % |
| indoor flying 3 | 0.27 | 0.32 | +17 % | -2 % to +41 % |

<!--/table-->

**Secondary hypotheses** on 12 synthetic recordings (exact sign-flip test, Holm correction):

<!--table:tests-->

| Id | comparison | mean change | 95 % interval | first better on | p | p (Holm) | Cohen's d_z | outcome |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| H1s | error M4 vs M3, nominal | +105 % | +56 % to +175 % | 1/12 | 0.0010 | 0.0039 | 1.39 | significant in the opposite direction |
| H2 | error M4 vs M3, intermittent degradation | +45 % | +4 % to +111 % | 2/12 | 0.0635 | 0.0635 | 0.57 | not supported |
| H3 | error M3 vs M2, nominal | -18 % | -25 % to -10 % | 10/12 | 0.0039 | 0.0117 | -1.19 | supported |
| H4 | recovery time M4 - M3 (s) | +0.83 | +0.24 to +1.56 | 1/12 | 0.0049 | 0.0117 | 0.69 | significant in the opposite direction |
| H5 | calibration error M4 - M3 | +0.29 | +0.24 to +0.35 | 0/12 | 0.0005 | 0.0029 | 2.90 | significant in the opposite direction |
| H7 | error M3 vs M0, nominal | -97 % | -98 % to -97 % | 12/12 | 0.0005 | 0.0029 | -11.93 | supported |

<!--/table-->

**Calibration.**

![Calibration](../figures/calibration.png)

On real data, the 90 % region of M3 contained the true velocity in <!--cov90_M3_hexacopter_nominal-->88 %<!--/--> of windows, that of M4 in only <!--cov90_M4_hexacopter_nominal-->40 %<!--/-->. The adaptive filter does not know when it is wrong.

**Reliability indicators.**

![Indicators](../figures/reliability_indicators.png)

The combined multiplier correlates with relative flow error on both recordings (<!--h6_indoor_flying2-->0.46<!--/-->, interval <!--h6_ci_indoor_flying2-->0.30 to 0.58<!--/-->; <!--h6_indoor_flying3-->0.32<!--/-->, interval <!--h6_ci_indoor_flying3-->0.18 to 0.44<!--/-->).
Density and fit residual contribute most.

## 14. Ablation studies

![Ablation](../figures/ablation.png)

<!--table:ablation-->

| Variant | intermittent, indoor flying 2 | intermittent, indoor flying 3 | nominal, indoor flying 2 | nominal, indoor flying 3 |
| :-- | --: | --: | --: | --: |
| M3 | 3.30 | 4.37 | 0.59 | 0.27 |
| M4 | 0.83 | 1.89 | 0.41 | 0.32 |
| abl_beta_0 | 6.93 | 10.00 | 0.39 | 0.35 |
| abl_beta_0.125 | 10.00 | 10.00 | 0.39 | 0.35 |
| abl_beta_0.25 | 4.85 | 0.97 | 0.41 | 0.37 |
| abl_beta_0.5 | 0.83 | 1.89 | 0.41 | 0.32 |
| abl_beta_1 | 0.95 | 0.68 | 0.42 | 0.32 |
| abl_no_coverage | 0.87 | 1.97 | 0.42 | 0.32 |
| abl_no_density | 0.96 | 1.17 | 0.41 | 0.32 |
| abl_no_gate | 0.97 | 0.54 | 0.78 | 0.31 |
| abl_no_inliers | 0.83 | 1.88 | 0.42 | 0.35 |
| abl_no_residual | 2.16 | 0.92 | 0.39 | 0.31 |
| abl_no_temporal | 0.99 | 1.09 | 0.44 | 0.34 |

<!--/table-->

In the nominal condition no single indicator matters, and even removing adaptation (*β* = 0) changes the error little. Under intermittent degradation, weak or no adaptation (*β* ≤ 0.25) often fails. Removing single indicators changes the result
within the large spread of replicates, so no indicator can be singled out. Without the gate, M4 is worse on indoor flying 2.

**Settings or adaptation?** *This exploratory analysis was designed after the first evaluation.* It varies noise settings and adaptation independently and also replaces single settings of M4 by those of M3.

![Post-hoc factorial](../figures/posthoc_factorial.png)

<!--table:factorial-->

| Settings tuned for | real, intermittent | real, nominal | synthetic, intermittent | synthetic, nominal | coverage at 90 %, real nominal |
| :-- | --: | --: | --: | --: | --: |
| M3, adaptation off | 3.80 | 0.40 | 0.51 | 0.20 | 0.88 |
| M3, adaptation on | 1.02 | 0.39 | 0.49 | 0.23 | 0.89 |
| M4 with gyr_noise of M3, adaptation off | 6.75 | 0.49 | 1.76 | 0.83 | 0.45 |
| M4 with gyr_noise of M3, adaptation on | 1.49 | 0.55 | 0.44 | 0.23 | 0.46 |
| M4 with plane_walk of M3, adaptation off | 4.47 | 0.40 | 1.76 | 1.51 | 0.68 |
| M4 with plane_walk of M3, adaptation on | 10.00 | 0.40 | 0.76 | 0.44 | 0.68 |
| M4 with sigma_flow of M3, adaptation off | 10.00 | 0.57 | 0.78 | 0.25 | 0.67 |
| M4 with sigma_flow of M3, adaptation on | 0.58 | 0.46 | 0.69 | 0.27 | 0.67 |
| M4, adaptation off | 8.32 | 0.37 | 1.47 | 1.29 | 0.41 |
| M4, adaptation on | 1.25 | 0.36 | 0.73 | 0.41 | 0.40 |

<!--/table-->

* **Nominal, real:** neither settings nor adaptation make a relevant difference (0.36 to 0.40).
* **Settings of M4 on synthetic data:** they assume little visual and gyroscope noise. Without adaptation the error is <!--post_synthetic_nominal_M4_off-->1.29<!--/-->; adaptation reduces it to <!--post_synthetic_nominal_M4_on-->0.41<!--/-->, still about twice that of M3. M4 rejects <!--gated_M4_synthetic_nominal-->21.4 %<!--/--> of the windows,
  M3 <!--gated_M3_synthetic_nominal-->5.4 %<!--/-->. Taking either the flow noise or the gyroscope noise from M3 removes most of the damage.
* **Good settings:** added to the settings of M3, adaptation costs a little on synthetic data (<!--post_synthetic_nominal_M3_off-->0.20<!--/--> to <!--post_synthetic_nominal_M3_on-->0.23<!--/-->) and helps under intermittent degradation of real data (<!--post_hexacopter_burst_M3_off-->3.80<!--/--> to <!--post_hexacopter_burst_M3_on-->1.02<!--/-->).
* **Reading:** adaptation behaves like a safety net. It limits damage from bad settings or bad data and adds nothing when both are good.

## 15. Computational efficiency

![Accuracy and cost](../figures/pareto.png)

<!--table:efficiency-->

| Configuration | ms per s of data | error M3 | error M4 | Pareto (M4) |
| :-- | --: | --: | --: | :-- |
| LK on time surfaces, 80 ms | 135.06 | 0.40 | 0.36 | yes |
| LK on time surfaces, 80 ms, 25 % of events | 154.40 | 0.47 | 0.52 |  |
| LK on time surfaces, 80 ms, 5 % of events | 176.14 | 10.00 | 5.81 |  |
| LK on time surfaces, 30 ms | 294.40 | 0.76 | 0.36 |  |
| LK on time surfaces, 50 ms | 180.37 | 0.36 | 0.32 | yes |
| LK on count images | 236.40 | 0.46 | 0.56 |  |
| LK on voxel grids | 120.92 | 0.38 | 0.36 | yes |
| Plane fitting (normal flow) | 54.01 | 0.76 | 0.72 | yes |

<!--/table-->

Measured on one thread of a shared cloud CPU with real event data. For the selected configuration, one window took <!--latency_median_ms-->9.1<!--/--> ms (median) and <!--latency_p99_ms-->16.3<!--/--> ms (99th percentile) in the front end and <!--filter_ms-->1.19<!--/--> ms in the filter.
Since the flow describes the mean motion over 80 ms, output also lags by about half that interval. Adaptation adds no measurable time.

* Fewer events did **not** reduce time: patch detection and tracking dominate, and they do not depend on the event count.
* Plane fitting is fastest but about half as accurate. Voxel grids are slightly cheaper than time surfaces at similar accuracy, and 50 ms windows are slightly more accurate at a third more cost.
* The event-triggered variant M5 skipped 59 % of the filter updates on real data with errors listed in Section 12.2. This saves little here because the front end still processes every window.

Energy was not measured.

## 16. Failure analysis

![Failure cases](../figures/failure_cases.png)

| Failure | Cause | Recognised by the system? |
|---|---|---|
| Scale loss on the car | metric scale unobservable at nearly constant velocity | no: rejected measurements hint at it, but the state is not flagged |
| Largest errors near the end of indoor flying 2 (all filters) | speed and distance trade off; direction stays correct within about 6 degrees (median) | partly |
| M4 on synthetic data | base noise tuned too low; the gate rejects valid measurements | no |
| Intermittent degradation (M3; M4 in one of six runs) | bad measurements pass the gate, then good ones are rejected | no |
| Stripes | motion along the edges is invisible | no |
| Severe event thinning | too few events per patch | through the density indicator |

The common pattern is that *direction* is estimated well and *magnitude* fails.

## 17. Discussion

**Answer to the research question.** This study does not demonstrate that adaptive fusion improves egomotion estimation. The two real recordings disagree about the direction of the effect, and the synthetic data point clearly against the adaptive
filter as tuned. Latency and cost were competitive, since adaptation is almost free.

**Secondary questions.**

1. *Representations:* time surfaces gave the most accurate dense flow. Voxel grids gave equal velocity accuracy.
2. *When vision becomes unreliable:* with few events, strong or intermittent noise, and one-dimensional texture.
3. *Can reliability be estimated?* Partly. Indicators correlate weakly to moderately with flow error, but they cannot see bias from a violated scene model.
4. *Adaptive or fixed noise?* No reliable advantage in nominal conditions. An advantage over the gated filter, but not over the ungated one, under intermittent degradation of real data.
5. *Density and rate:* half the events and half the update rate were tolerated; 10 % of the events were not.
6. *Failure of the adaptive approach:* when its base noise is set too low, adaptation repairs only part of the damage, since the multiplier is relative.
7. *Recognising unreliable estimates:* no. M4 claimed much more certainty than it had.

**Methodological lesson.** Tuning on mean error alone selected overconfident settings, and two development recordings were not enough to expose this. A tuning objective that also rewards calibration, such as a likelihood score, would be the first change.
The timing error had passed all tests because those used constant velocity. A test must contain the situation in which a defect becomes visible.

**Comparator.** The classical innovation-based filter (IAE) was close to M3 on synthetic data. On real data it was unreliable, with one breakdown and the lowest coverage. A likely reason is that it lowers the assumed noise after a run of small innovations, even when
these are small only because the filter follows the measurements.

## 18. Limitations

* Two primary recordings from one room, one platform and one sensor.
* No second real dataset; synthetic scenes satisfy the planar model exactly and are not evidence about real cameras.
* Degradation was applied artificially.
* Planar scene model, neglected offset between sensors, declared scene-distance prior.
* The evaluation is a corrected repetition; the first results were known before it. The factorial analysis is exploratory.
* No comparison with published systems was run, and no independent person has reviewed code or conclusions.

Complete list: [`docs/limitations.md`](../docs/limitations.md).

## 19. Reproducibility {#reproducibility}

Code, plan, settings, results and checksums are public in the [repository](https://github.com/saeedzns/EventMotion). The tables and most numbers here are inserted from the result files by a script and checked by automated tests. The [guide](../docs/reproducibility.md)
describes verification without data, with one recording, and in full. Results may differ slightly between machines because the filters are sensitive to rounding.

**Provenance.** The owner provided the research direction. An AI assistant wrote the code, ran the experiments and drafted this report. The owner has not yet verified them independently ([details](../docs/AUTHORSHIP_AND_PROVENANCE.md)).

## 20. Future research

1. Tune with a proper scoring rule and check calibration on held-out development data, then repeat the comparison on **new** recordings.
2. Share noise settings between fixed and adaptive filters by design.
3. Replicate on a second real dataset with stronger motion.
4. Replace the single plane by several depths, and detect scale unobservability explicitly.
5. Study event-triggered updates in the front end, where the cost lies. A spiking implementation would be a separate project with its own measurements.

## 21. Conclusion

Adaptive visual noise did not pass a test that was specified in advance, in the first evaluation or in its corrected repetition. It limited damage when event data were degraded intermittently, but it did not improve accuracy under normal
conditions, and the filter tuned with it was overconfident and transferred poorly to synthetic data. For this type of system, honest base noise and simple outlier rejection matter more than adaptive weighting.

## 22. References
