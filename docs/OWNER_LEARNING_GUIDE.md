# Learning guide

This guide lets the repository owner understand, reproduce, change and independently defend EventMotion. It assumes statistics, data science, Python,
machine learning and basic computer vision; it teaches event sensing, inertial navigation and filtering.

**How to use it.** Work through the modules in order. Do the exercises *before* opening [Part C](#part-c-expected-answers). Record your own work in the
[completion record](#completion-record). **Nothing in that record is marked complete, because the owner has not yet reported completing it.**

* [Part A: sixteen modules](#part-a-modules)
* [Part B: independent Kalman filter and owner exercises](#part-b-independent-work)
* [Part C: expected answers](#part-c-expected-answers)
* [Completion record](#completion-record)

Setup for the code exercises (no dataset needed):

```bash
pip install -e ".[dev]"
python - <<'PY'
from eventmotion.datasets.synthetic import make_sequence
s = make_sequence("rich", duration=6.0, seed=3, small=True)   # 120 x 90 pixels, exact ground truth
print(len(s.events), s.acc.shape, s.gt.v_cam.shape)
PY
```

Equation numbers refer to [`mathematical_foundations.md`](mathematical_foundations.md). Reading keys refer to [`references.bib`](references.bib).

---

# Part A: modules

## 1. Event-camera fundamentals

**Objectives.** Explain when a pixel fires; predict how event rate changes with contrast, speed and noise; name the main non-idealities.
**Prerequisites.** Logarithms, derivatives, Poisson processes.

**Mathematics.** A pixel remembers the log intensity at its last event and fires when `|L(t) - L_ref| >= C`. For a moving edge with log contrast `A`, each pixel it crosses emits about
`A/C` events. An edge of length `l` px moving at `u` px/s therefore produces about `(A/C) l u` events per second.

**Worked example.** `A = 1.0`, `C = 0.2`, `l = 100`, `u = 300`: 5 events per pixel and 150,000 events/s. At twice the speed the *rate* doubles but the number of events per pixel does not.

**Code.** `datasets/synthetic.py::_simulate` (threshold crossing), `events/preprocessing.py`.

**Coding exercise.** Simulate `make_sequence` with `threshold=0.2` and `0.4` (same seed, `noise_rate=0`) and compare event counts with the `A/C` prediction.
**Debugging exercise.** A colleague changes `ref[i, j] += s * c` to `ref[i, j] = val`. Predict the effect on high-contrast edges, then test it in a copy of the function.
**Questions.** (a) Why do few events not prove that the sensor is broken? (b) Why does microsecond resolution not imply microsecond accuracy?
**Reading.** gallego2022survey, lichtsteiner2008dvs.
**Done when** you can derive the edge-rate formula without notes and explain two non-idealities.

## 2. Event representations

**Objectives.** Construct count images, time surfaces and voxel grids; state what each discards.
**Prerequisites.** Module 1, histograms.

**Mathematics.** Count image `H(x) = sum_k 1[x_k = x]`. Time surface `T(x) = exp(-(t - t_last(x)) / tau)`. Voxel grid: `V(b, x) = sum_k p_k max(0, 1 - |b - b*(t_k)|)` with
`b* = (B-1)(t - t_0)/(t_1 - t_0)`, which spreads each event linearly over two bins and conserves total polarity.

**Worked example.** `B = 5`, window 0 to 40 ms, event at 15 ms: `b* = 1.5`, so weights 0.5 and 0.5 in bins 1 and 2.

**Code.** `events/representations.py`; use in `optical_flow/frontend.py::run_frontend`.

**Coding exercise.** Verify numerically that `voxel_grid(...).sum()` equals the summed polarity (+1/-1) of the window.
**Debugging exercise.** Flow from voxel images is 18 % too small. The code divides displacement by the full window length. What is wrong? (This happened in this project; see `voxel_half_separation`.)
**Questions.** (a) Which representation is invariant to event count? (b) Why can polarity cancel an edge in a voxel grid?
**Reading.** gallego2022survey, lagorce2017hots, zhu2019unsupervised.
**Done when** you can explain which representation you would choose at low event rate and why.

## 3. Optical flow

**Objectives.** Derive the aperture problem; estimate normal flow from a time surface; read flow error metrics.
**Prerequisites.** Least squares, image gradients.

**Mathematics.** On the surface `t = S(x)` an edge moving with `u` satisfies `grad S . u = 1`, Eq. (1). One equation, two unknowns: only the component along `grad S` is known,
with magnitude `1/|grad S|`. Lucas-Kanade solves `(sum g g^T) d = -sum g dI` over a patch and needs both eigenvalues of `sum g g^T` to be large.

**Worked example.** True flow `(100, 100)` px/s, vertical edge with normal `(1, 0)`: normal speed 100 px/s. Reporting `(100, 0)` as *full* flow gives an end-point error of 100 px/s although the measurement is perfect.

**Code.** `optical_flow/plane_fitting.py`, `optical_flow/lucas_kanade.py`, `evaluation/metrics.py::flow_metrics`.

**Coding exercise.** Create an ideal time surface `S(x, y) = 0.01 x` and recover 100 px/s by fitting a plane with `np.linalg.lstsq`.
**Debugging exercise.** Remove the refractory filter (`refractory=0`) and compare normal-flow errors. Explain the bias.
**Questions.** (a) Why does this project use normal flow as a scalar constraint? (b) Why report coverage next to end-point error?
**Reading.** benosman2014flow, rueckauer2016flow, zhu2018evflownet.
**Done when** you can explain why a low end-point error on few pixels is not a good flow estimate.

## 4. Camera geometry

**Objectives.** Project, undistort and differentiate a camera model.
**Prerequisites.** Matrices, chain rule.

**Mathematics.** `x = X/Z`, pixel `u = f x + c` without distortion. Equidistant (fisheye) model: `theta = atan(r)`, `theta_d = theta (1 + k1 theta^2 + ...)`, `x_d = x theta_d / r`.
Flow transforms with the Jacobian: `u_px = J(x) dx/dt`; an edge normal in pixels transforms with `J^T`.

**Worked example.** `f = 200`, point at normalised `x = 0.5`: pixel offset 100 (pinhole) but `200 atan(0.5) = 92.7` (equidistant, `k = 0`).

**Code.** `geometry/camera.py`.

**Coding exercise.** Check `distort_jacobian` against central differences at ten random points.
**Debugging exercise.** Swap `cx` and `cy` in a copy of the calibration and list which symptoms appear first: residual, rotation estimate or velocity?
**Questions.** (a) Why transform normals with `J^T` rather than `J`? (b) Where in the image is ignoring distortion worst?
**Reading.** longuet1980retinal, zhu2018mvsec.
**Done when** you can undistort one pixel by hand with one Newton step.

## 5. Three-dimensional motion

**Objectives.** Derive Eq. (2); explain scale ambiguity and the planar model.
**Prerequisites.** Module 4, cross products.

**Mathematics.** `dX/dt = -w x X - v`. Differentiating `x = X/Z` gives rotational flow independent of depth and translational flow proportional to `1/Z`. For a plane `m . X = 1`, Eq. (3):
`G = -([w]_x + v m^T)`.

**Worked example.** `v = (0.5, 0, 0)` m/s, `Z = 2` m, image centre: `dx/dt = -0.25 1/s`, i.e. -50 px/s at `f = 200`. `v = (1, 0, 0)` with `Z = 4` m gives the *same* flow.

**Code.** `geometry/planar_motion.py`.

**Coding exercise.** Choose `w, v, m`, build `theta` with `theta_from_matrix(flow_matrix(w, v, m))`, scale `(2v, m/2)` and confirm `theta` is unchanged.
**Debugging exercise.** Flip the sign of `v` in `theta_and_jacobian` (in a copy). Which test fails first and why?
**Questions.** (a) Why can M1 not output metres per second? (b) What happens to the fit when a box stands in front of the wall?
**Reading.** longuet1980retinal, ren2024normalflow.
**Done when** you can explain on paper why flow alone is not a velocity measurement.

## 6. IMU measurements

**Objectives.** Interpret specific force; compute drift from bias and tilt.
**Prerequisites.** Kinematics.

**Mathematics.** `a_m = R^T (a - g) + b_a + n_a`, `w_m = w + b_g + n_g`. Position error grows as `b_a t^2/2`, `g e t^2/2` for tilt `e`, and `g b_g t^3/6`.

**Worked example.** `b_g = 0.01 rad/s`, 5 s: tilt 0.05 rad, position error `9.81 x 0.01 x 125 / 6 = 2.04` m.

**Code.** `imu/propagation.py`; initialisation in `fusion/eskf.py::run_fusion`.

**Coding exercise.** Propagate a stationary IMU with `b_a = 0.05` for 10 s using `propagate_state` and compare with 2.5 m.
**Debugging exercise.** The filter thinks a resting camera falls at 9.81 m/s^2. Which sign convention was mixed up?
**Questions.** (a) What does an accelerometer read in free fall? (b) Why does vibration with zero mean still hurt?
**Reading.** sola2017quaternion, forster2017preintegration.
**Done when** you can predict M0's error after 1, 2 and 5 s from its bias uncertainty.

## 7. Coordinate transformations

**Objectives.** Use `R_ab` consistently; use exponential and logarithm maps.
**Prerequisites.** Rotation matrices.

**Mathematics.** `x_a = R_ab x_b`, `R_ac = R_ab R_bc`, `R_ab^T = R_ba`. `Exp(phi) = I + sin|phi|/|phi| [phi]_x + (1-cos|phi|)/|phi|^2 [phi]_x^2`. Body-frame rates update on the right: `R <- R Exp(w dt)`.

**Worked example.** World velocity `(1, 0, 0)`, body rotated +90° about z: `R^T v = (0, -1, 0)`.

**Code.** `geometry/so3.py`; `R_ci` handling in `fusion/eskf.py::_measurement_jacobian`.

**Coding exercise.** Show numerically that `Exp(a) Exp(b) != Exp(a + b)` for large angles and quantify the difference for 1°, 10° and 60°.
**Debugging exercise.** Replace `R_ci` by its transpose for a synthetic sequence whose IMU frame you rotated by 90°. Describe the error pattern in the velocity components.
**Questions.** (a) Why is velocity compared in the camera frame? (b) Why does yaw have no absolute reference here?
**Reading.** sola2017quaternion.
**Done when** you can trace every frame change from gyroscope sample to predicted flow.

## 8. Kalman filtering

**Objectives.** Derive the scalar filter; connect it to Bayesian updating of Gaussians.
**Prerequisites.** Conditional Gaussian distribution.

**Mathematics.** Predict `x = F x`, `P = F P F^T + Q`. Update `S = H P H^T + R`, `K = P H^T S^-1`, `x += K r`, `P = (I-KH) P (I-KH)^T + K R K^T`.
Precision form: `1/P+ = 1/P + 1/R` in the scalar case, the familiar normal-normal posterior.

**Worked example.** `P = 4, R = 1, r = 2`: `K = 0.8`, state change 1.6, `P+ = 0.8`. With `R = 16`: 0.2, 0.4, 3.2.

**Code.** `fusion/eskf.py::kalman_update` (noise already whitened, so `R = I`).

**Coding exercise.** Part B, Exercise 0.
**Debugging exercise.** Use `P = (I - K H) P` with a gain computed from a wrong `R`. Show that the covariance is then wrong while the Joseph form stays valid.
**Questions.** (a) What happens for `R -> 0` and `R -> infinity`? (b) Does a small `P` prove a small error?
**Reading.** kalman1960, barshalom2001.
**Done when** you have completed Exercise 0 without looking at the repository's filter.

## 9. Extended Kalman filtering

**Objectives.** Linearise a nonlinear model; explain error states and iterated updates.
**Prerequisites.** Modules 7 and 8, Jacobians.

**Mathematics.** Use `F = df/dx`, `H = dh/dx` at the estimate. Rotations have three degrees of freedom but nine numbers; the *error state* `R = R_hat Exp(dth)` keeps the covariance 3 x 3 and non-singular.
The iterated update re-evaluates `H` at the corrected state: `r_1 = z - h(x_1) + H_1 dx`.

**Worked example.** `h(x) = x^2`, `x_hat = 1`, `P = 1`, `R = 0.1`, `z = 4`: one EKF step gives `K = 2/4.1`, `x = 2.46`. Relinearising at 2.46 gives 2.04, and the iterates converge to 1.994.

**Code.** `imu/propagation.py::transition`, `fusion/eskf.py::_run`.

**Coding exercise.** Reproduce the worked example, then plot the estimate over five iterations.
**Debugging exercise.** Delete the term `m m^T R_ci [R^T v]_x` from `transition`. Which test detects it?
**Questions.** (a) Why is `v m^T` a hard measurement for a single linearisation? (b) Can an EKF be over-confident with perfect noise parameters?
**Reading.** sola2017quaternion, li2013consistent, bloesch2015rovio.
**Done when** you can derive the `dv/dth` block.

## 10. Visual-inertial sensor fusion

**Objectives.** Explain what each sensor contributes and when scale is observable.
**Prerequisites.** Modules 5, 6 and 9.

**Mathematics.** Vision gives `v m^T` and `w`; the accelerometer gives metric *changes* of `v`. If acceleration is zero, `(s v, m/s)` fits all data equally well for every `s`.

**Worked example.** Speed changes from 1 to 2 m/s in 1 s while `v/d` changes from 0.5 to 1.0 1/s. The accelerometer reports 1 m/s; `d = 1/(1.0 - 0.5) = 2` m. With constant speed the difference is 0/0.

**Code.** `fusion/eskf.py`, `fusion/models.py`.

**Coding exercise.** Run M3 on synthetic sequences with `amplitude` 0.2, 0.6 and 1.4 and plot velocity error relative to signal.
**Debugging exercise.** A filter works indoors and has the correct *direction* but the wrong *speed* on a car. Explain without assuming a bug.
**Questions.** (a) What does the plane prior do when scale is unobservable? (b) Why is loose use of a visual velocity in m/s misleading here?
**Reading.** weiss2012onboard, mourikis2007msckf, zhu2017evio, xu2024tight, lu2024velometer.
**Done when** you can explain the car results of this project without calling them a tuning problem.

## 11. Adaptive covariance estimation

**Objectives.** Contrast gating, indicator-based and innovation-based adaptation.
**Prerequisites.** Modules 8 to 10.

**Mathematics.** Eq. (8): `gamma = clip(prod q_i^(-2 beta))`. IAE estimates the scale from `mean(r^T r - tr(H P H^T))/n`. A gate is the extreme case with `gamma` in {1, infinity}.

**Worked example.** Residual scale four times its reference, everything else nominal, `beta = 0.5`: `q = 0.25`, `gamma = 4`, so the assumed standard deviation doubles.

**Code.** `uncertainty/reliability.py`, `fusion/eskf.py::_run` (branches `adaptive`, `iaw`, `gate`).

**Coding exercise.** Corrupt 20 consecutive synthetic windows with added noise in `z` and plot `gamma` for M4 and IAE. Which reacts, and why?
**Debugging exercise.** Set `gamma_min = 1e-6`. Construct a case in which this makes the filter fail.
**Questions.** (a) Which errors are invisible to every indicator? (b) Why can adaptation and the gate interact badly?
**Reading.** mehra1970, mohamed1999adaptive, asil2025adaptive, huber1964.
**Done when** you can name one situation in which each of the three mechanisms is best.

## 12. Uncertainty calibration

**Objectives.** Compute NEES, NIS and coverage; diagnose over-confidence.
**Prerequisites.** Chi-square distribution.

**Mathematics.** `e^T P^-1 e ~ chi2(n)` for a consistent filter: mean `n`, median about `n - 2/3`. Coverage at 95 % is the share of samples with NEES below `chi2_0.95(n)`.

**Worked example.** `n = 3`, mean NEES 27: errors are about `sqrt(27/3) = 3` times larger than claimed.

**Code.** `evaluation/metrics.py::consistency`.

**Coding exercise.** Draw errors from `N(0, 4 P)` and evaluate them against `P`; compare empirical coverage with `chi2.cdf(chi2.ppf(0.95, 3)/4, 3)`.
**Debugging exercise.** NIS is fine but NEES is 20 times too large. Name two possible causes.
**Questions.** (a) Can a filter be calibrated and useless? (b) Why are consecutive NEES values not independent?
**Reading.** barshalom2001, li2013consistent.
**Done when** you can read the calibration figure and state how wrong the claimed intervals are.

## 13. Experimental design

**Objectives.** Separate development from test data; define estimands and decision rules before seeing results.
**Prerequisites.** Basic experimental statistics.

**Mathematics.** The *winner's curse*: the minimum of `k` noisy scores with noise `sigma` is biased downwards by about `sigma sqrt(2 log k)`. Selecting among 120 settings therefore exaggerates development performance.

**Worked example.** `sigma = 0.3`, `k = 120`: expected optimism is close to 0.8 in log error if all settings are equally good (the asymptotic formula gives 0.93).

**Code.** `docs/research_protocol.md`, `configs/benchmark.yaml`, `experiments/tune.py`.

**Coding exercise.** Simulate the worked example and compare simulation with formula.
**Debugging exercise.** A report states "M4 tuned on 480 settings beats M3 tuned on 120". What is wrong and how would you repair it?
**Questions.** (a) Why are window-phase replicates not independent samples? (b) Which result would have falsified H1?
**Reading.** zhang2018tutorial, choi2025statistical.
**Done when** you can defend the partition and name its weakest point.

## 14. Statistical evaluation

**Objectives.** Use paired, sequence-level inference; explain block bootstrap, sign-flip test and Holm correction.
**Prerequisites.** Hypothesis testing.

**Mathematics.** With `n` pairs the exact sign-flip test has `2^n` equally likely statistics, so the smallest two-sided p-value is `2/2^n`. Holm multiplies the i-th smallest p-value by `(k - i + 1)`.

**Worked example.** Two real test sequences: smallest possible p is 0.5. No test on two sequences can be significant, whatever the effect.

**Code.** `evaluation/statistics.py`, `experiments/analyse.py`.

**Coding exercise.** Take autocorrelated errors (AR(1), 0.95) and compare a naive bootstrap interval with a block bootstrap interval.
**Debugging exercise.** Someone runs a t-test over 1500 windows per sequence and reports p < 1e-20. Explain the mistake.
**Questions.** (a) Why analyse log ratios? (b) Why report effect sizes when p is small?
**Reading.** efron1986bootstrap, holm1979, choi2025statistical.
**Done when** you can recompute one interval of the report from `results/frozen/blocks.json`.

## 15. Computational profiling

**Objectives.** Measure latency honestly; distinguish throughput, latency and utilisation.
**Prerequisites.** None beyond Python.

**Mathematics.** Real-time factor = processing time / data time. Output delay = half a window + processing latency. Tail latency (p95, p99) decides whether a controller misses deadlines, not the median.

**Worked example.** 50 ms windows processed in 8 ms: real-time factor 0.16, output delay about 25 + 8 = 33 ms. Cutting processing to 4 ms improves delay by only 12 %.

**Code.** `experiments/profile_compute.py`, `latency` in `VisualMeasurements`.

**Coding exercise.** Profile two window lengths on a synthetic sequence and plot median and p99 latency.
**Debugging exercise.** The first window takes 3 s. Why, and how must the benchmark treat it?
**Questions.** (a) Why can no energy claim be derived from CPU time? (b) What does M5 save, and what does it not save?
**Reading.** gallego2022survey (hardware sections), liu2019eventdriven.
**Done when** you can state all conditions needed to reproduce a latency number.

## 16. Failure analysis

**Objectives.** Attribute failures to sensor, model, estimator or evaluation.
**Prerequisites.** All previous modules.

**Mathematics.** Decompose velocity error into direction and magnitude: `|e|^2 = (|v_hat| - |v|)^2 + 2 |v_hat||v|(1 - cos a)`. A magnitude-dominated error points to scale; a direction-dominated error points to flow, rotation or time alignment.

**Worked example.** `|v| = 8`, `|v_hat| = 3`, angle 8°: `25 + 0.47`, so 98 % of the squared error is scale.

**Code.** `results/frozen/series/`, `experiments/evaluate_flow.py`, `docs/limitations.md`.

**Coding exercise.** Load one frozen series, compute the decomposition over time and find the interval with the largest error.
**Debugging exercise.** Error rises only during acceleration and is proportional to it. What do you check first?
**Questions.** (a) How would you distinguish a moving object from a violated plane? (b) Why must diverged runs stay in the average?
**Reading.** zhang2018tutorial, shiba2022secrets.
**Done when** you have written half a page explaining the worst run of the frozen results.

---

# Part B: independent work

## Exercise 0: your own Kalman filter

Write `kf_owner.py` **from Module 8 only**. Do not open or copy `fusion/eskf.py`.

1. *Model.* State `(position, velocity)`, `dt = 0.1`, `F = [[1, dt], [0, 1]]`, white acceleration noise with variance `q = 0.5`,
   `Q = q [[dt^4/4, dt^3/2], [dt^3/2, dt^2]]`, position measurements with variance `r = 1`.
2. *Simulate* 200 steps with a fixed seed from the same model.
3. *Implement* predict and update as two functions. Allowed: NumPy. Not allowed: filtering libraries.
4. *Check* symmetry and positive definiteness at every step.
5. *Check* that the posterior position variance converges to the steady state of the Riccati equation (iterate the covariance equations until they stop changing).
6. *Check consistency*: mean NEES over 200 Monte Carlo runs should be close to 2. Derive the acceptance interval from the chi-square distribution with 400 degrees of freedom.
7. *Break it on purpose*: filter with `r = 0.05` and with `r = 20`. Report RMSE, NEES and gain.
8. *Extend it*: make `r` jump from 1 to 25 for steps 80 to 120. Compare fixed `r`, a 99 % gate, and the true time-varying `r`.

## Exercises 1 to 9

1. **State vector.** Explain each of the 18 error states: unit, frame, why it is needed, how it becomes observable.
2. **Measurement update.** Derive `S`, `K` and the Joseph form from the requirement that `K` minimises `trace(P+)`.
3. **Measurement covariance.** Run M3 with `sigma_flow` multiplied by 0.1, 1 and 10 on a synthetic sequence. Predict accuracy, NIS and NEES *before* running.
4. **Coordinate-frame errors.** Ask someone to transpose `R_ci`, negate the gyroscope, or swap two camera axes in a copy of the code without telling you which. Identify the fault from plots alone.
5. **Timestamp misalignment.** Run with `time_offset` 0 and 50 ms. Show that the extra error correlates with acceleration or angular rate rather than with speed. Then explain why the 25 ms error of freeze 1
   (`results/superseded/README.md`) could not be found with a constant-velocity test, and what `test_measurement_describes_its_stated_interval` does differently.
6. **Trajectory plot.** Using the dashboard's trajectory page, explain for one sequence which part of the position error is initial heading, which is scale and which is drift.
7. **Adaptive failure.** Give two mechanisms by which M4 can be worse than M3, and find frozen evidence for or against each.
8. **Reproduction.** Reproduce at least one frozen result with `docs/reproducibility.md` and report the difference.
9. **Prediction.** Change one parameter of `configs/models_frozen.json` (in a copy), write down a quantitative prediction, run it, and compare.

---

# Part C: expected answers

**Module 1.** Counts fall by roughly half (not exactly: thresholds are quantised against finite contrast). Debugging: only one event per crossing step is registered in the reference, so multi-event bursts at strong edges are
lost and timing becomes frame-rate dependent. (a) No motion or no texture also gives few events. (b) Latency and jitter depend on illumination and circuit bandwidth.

**Module 2.** The sums agree up to floating-point error. Debugging: the first and last bin pairs have centroids closer together than the full window; use centroid separation. (a) The time surface stores only recency and is insensitive to counts.
(b) Both polarities at one pixel within a bin cancel.

**Module 3.** `lstsq` returns gradient `(0.01, 0)`. Debugging: later events in a burst refresh the surface behind the edge and flatten or distort the gradient, biasing speed. (a) It is what is actually measured.
(b) Errors are computed where flow exists; a method may avoid hard pixels.

**Module 4.** Agreement to about 1e-6. Debugging: with a 346 x 260 sensor the centre moves by tens of pixels, which first acts like a false rotation (constant image shift) and raises the residual off-centre. (a) `n . u = n^T J dx = (J^T n) . dx`.
(b) Far from the optical axis.

**Module 5.** `theta` depends only on the product `v m^T`. Debugging: the finite-difference or synthetic flow tests in `test_geometry.py`. (a) `v` and `m` are only known as a product. (b) Its points have a different `1/Z`; the robust fit
rejects them if few, and the plane is biased if many.

**Module 6.** 2.5 m. Debugging: the sign of gravity; at rest `a_m = -R^T g`, so adding instead of subtracting gives 2 g or free fall. (a) Zero. (b) Aliasing, clipping, scale errors and sample-timing jitter rectify it.

**Module 7.** The difference grows with the commutator `[a, b]/2`. Debugging: components are permuted or negated while the speed looks right. (a) It needs no alignment of world frames. (b) Gravity is invariant to rotation about the vertical.

**Module 8.** Debugging: `(I-KH)P` assumes the optimal gain. (a) The state jumps to the measurement; the measurement is ignored. (b) No, `P` only reflects assumptions.

**Module 9.** The iterates approach the maximum-a-posteriori value, slightly below 2. Debugging: `test_transition_matrix_matches_finite_differences`. (a) It is bilinear: the derivative with respect to each factor depends on the other. (b) Yes, linearisation at wrong states adds
information that does not exist.

**Module 10.** Relative error falls with stronger acceleration. Debugging: nearly constant speed makes scale unobservable while direction stays observable. (a) It supplies the scale. (b) Vision never measured metres.

**Module 11.** M4 reacts only if the corruption changes an indicator; altering `z` alone does not change density, residual or coverage, so mainly the temporal indicator responds. IAE reacts through the innovation. Debugging: one very clean but wrong
window obtains almost unlimited weight. (a) Consistent bias: moving objects, wrong plane, clock offset. (b) Raised noise lowers NIS, so the gate accepts measurements it used to reject.

**Module 12.** `chi2.cdf(7.815/4, 3)` is about 0.42. Debugging: unmodelled bias, or correlated measurement noise treated as independent. (a) Yes, if it claims huge and correct uncertainty. (b) Errors persist over many windows.

**Module 13.** The simulated expectation of the minimum of 120 normals is about -2.6 sigma, i.e. 0.77. Debugging: unequal tuning budgets; repeat with equal budgets. (a) They share data, scene and trajectory. (b) Both intervals above zero contradict it; overlap with zero leaves it unsupported.

**Module 14.** The block interval is several times wider. Debugging: windows are not independent; the sequence is the unit. (a) Errors are positive and multiplicative; a ratio treats both directions equally. (b) Significance does not measure relevance.

**Module 15.** Debugging: just-in-time compilation; run a warm-up and exclude it, and say so. (a) Power was not measured and depends on frequency, memory traffic and idle consumption. (b) It saves filter updates; it does not save the front end, which dominates cost.

**Module 16.** Debugging: time offset between the sensors or against the reference. (a) A moving object has a spatially compact set of residuals that moves with it; plane violation is static and depth dependent. (b) Removing them rewards a method for failing completely.

**Exercise 0.** Steady-state posterior position variance: iterate the Riccati recursion; your simulation must match it to numerical precision because the covariance does not depend on data. Mean NEES near 2, with a 95 % interval of about 1.73 to 2.29 for 200 runs at one time step. `r = 0.05`:
high gain, noisy estimate, NEES far above 2. `r = 20`: sluggish estimate, NEES below 2 initially but bias during manoeuvres. In step 8 the true time-varying `r` is best on average, a gate helps against rare outliers but discards useful information when *all* measurements are moderately noisy.

**Exercise 1.** Position (m, world, integrates velocity; not observable absolutely), velocity (m/s, world; via flow and scale), attitude error (rad, body; roll and pitch via gravity, yaw relative only), accelerometer bias (m/s^2, body; needs rotation or good velocity), gyroscope bias (rad/s, body; from
visual rotation), scaled plane normal (1/m, camera; from flow and known velocity).

**Exercise 2.** Set the derivative of `trace((I-KH)P(I-KH)^T + KRK^T)` with respect to `K` to zero: `K(HPH^T + R) = PH^T`.

**Exercise 3.** Too small: follows visual errors, large NIS, many gate rejections, high NEES. Too large: trusts the IMU, small NIS, larger drift, NEES closer to or below nominal.

**Exercise 4.** Transposed extrinsics permute components; a negated gyroscope makes residuals grow with angular rate; swapped axes keep the speed but break the direction.

**Exercise 5.** To first order the error is `offset x dv/dt` plus `offset x w x v`.

**Exercise 6.** Heading error rotates the whole path, scale stretches it, drift bends it progressively.

**Exercise 7.** Candidates: confident but biased measurements; inflation that lets the filter drift with a poor accelerometer; interaction with the gate; overfitted settings. Use `results/frozen/statistics.json` and the ablation table.

**Exercises 8 and 9.** No fixed answer. A good record contains command, commit, prediction, outcome and explanation.

---

# Completion record

To be filled in by the owner only.

| Item | Status | Date | Notes |
|---|---|---|---|
| Module 1 | not started | | |
| Module 2 | not started | | |
| Module 3 | not started | | |
| Module 4 | not started | | |
| Module 5 | not started | | |
| Module 6 | not started | | |
| Module 7 | not started | | |
| Module 8 | not started | | |
| Module 9 | not started | | |
| Module 10 | not started | | |
| Module 11 | not started | | |
| Module 12 | not started | | |
| Module 13 | not started | | |
| Module 14 | not started | | |
| Module 15 | not started | | |
| Module 16 | not started | | |
| Exercise 0 | not started | | |
| Exercise 1 | not started | | |
| Exercise 2 | not started | | |
| Exercise 3 | not started | | |
| Exercise 4 | not started | | |
| Exercise 5 | not started | | |
| Exercise 6 | not started | | |
| Exercise 7 | not started | | |
| Exercise 8 | not started | | |
| Exercise 9 | not started | | |
