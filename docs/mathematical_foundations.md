# Mathematical foundations

Notation: bold is omitted; `R_ab` maps coordinates in frame *b* to frame *a*; `[a]_x` is the
skew-symmetric matrix with `[a]_x b = a x b`. Frames: `w` estimator world (z up), `i` IMU, `c` camera
(x right, y down, z forward). Citation keys refer to [`references.bib`](references.bib).

## 1. Event-camera model

A pixel at `x` stores the log intensity `L = log I` at its last event and emits an event
`e_k = (x_k, t_k, p_k)` when

```
| L(x_k, t_k) - L(x_k, t_k - dt_k) | >= C,     p_k = sign of the change,
```

with contrast threshold `C` (typically 0.1 to 0.5) [gallego2022survey, lichtsteiner2008dvs]. A first-order
expansion with brightness constancy `dL/dt + grad(L) . u = 0` gives

```
p_k C  ~  - grad(L) . u  dt_k .
```

Consequences used in this project:

* **Events need motion and texture.** The rate is proportional to `|grad L . u| / C`; it vanishes at rest and
  for motion parallel to an edge. *Few events* may therefore mean *no motion*, not *a bad sensor*.
* **Sparsity.** Only edges fire, so coverage of the image is a separate property from event count.
* **Non-idealities.** Background activity (spontaneous events), hot pixels, threshold mismatch between pixels,
  refractory periods, and bursts of several events per edge crossing. Timestamps have µs *resolution*, but the
  photoreceptor adds an illumination-dependent *latency* and jitter that can be much larger.

**Worked example.** An edge with log contrast 1.4 crossing a pixel with `C = 0.2` gives a burst of about 7 events.
Only the first marks the arrival of the edge, hence the refractory rule in
`optical_flow/frontend.py::_update_filtered`.

## 2. Image motion

### 2.1 Aperture problem and normal flow

`dL/dt = -grad(L) . u` is one equation in two unknowns. Along a straight edge only the component of `u` along the edge normal
is observable. For the surface of active events `t = S(x)` (time of the latest event at `x`), an
edge moving with velocity `u` satisfies `grad(S) . u = 1` [benosman2014flow]. With `g = grad(S)`:

```
(g/|g|) . u = 1/|g|                                                           (1)
```

`1/|g|` is the *normal speed*. We estimate `g` by least-squares plane fitting on a `(2r+1)^2` patch
(`optical_flow/plane_fitting.py`) and use (1) as **one scalar constraint**, never as a full flow vector.

**Worked example.** If neighbouring pixels in x fire 10 ms apart, `g = (0.01, 0)` s/px and the
normal speed is 100 px/s (this is `test_plane_fit_on_ideal_moving_edge`).

### 2.2 Rotation, translation and depth

A static point `X` in the camera frame moves as `dX/dt = -w x X - v`, where `v, w` are the camera's
linear and angular velocity in its own frame. Projecting with `x = X/Z, y = Y/Z` [longuet1980retinal]:

```
dx/dt = (1/Z) A(x) v + B(x) w
A = [ -1  0  x ;  0 -1  y ]
B = [ x y   -(1+x^2)   y ;  1+y^2   -x y   -x ]                                (2)
```

* the rotational part is **independent of depth**;
* the translational part depends only on `v/Z`, so vision alone cannot separate speed from distance;
* a point on an independently moving object adds its own velocity to `v` and violates (2).

**Therefore optical flow is not a measurement of metric translation.** It constrains `w` and `v/Z`.

### 2.3 Planar scene model

Per-point depth is unknown, so we need a structural assumption. We use a locally planar scene
`m . X = 1`, where `m = n/d` is the unit normal divided by distance (units 1/m). Then `1/Z = m . (x, y, 1)` and

```
dX/dt = G X,      G = -( [w]_x + v m^T )                                      (3)
```

The image velocity depends on `G` only up to `G + c I`; eight parameters

```
theta = (G11-G33, G12, G13, G21, G22-G33, G23, G31, G32)
```

remain, and any scalar constraint `e . dx/dt = s` is **linear** in them (`geometry/planar_motion.py::design_rows`):

```
e . dx/dt = [e1 x, e1 y, e1, e2 x, e2 y, e2, c3 x, c3 y] theta,   c3 = -(e1 x + e2 y)       (4)
```

With pixel measurements and lens distortion, `u_px = J(x) dx/dt`, so (1) becomes `(J^T g/|g|) . dx/dt = 1/|g|`, i.e.
(4) with `e = J^T g/|g|` (px).

**What the plane buys and costs.** A wall, floor or distant scene is well approximated. Boxes,
people and corridors are not: the residual grows and the estimate becomes biased. This is a *known, testable
violation*, not a hidden one.

**Decomposition ambiguity.** `theta` determines `[w]_x + v m^T` only up to two generic solutions and the scale
`(v, m) -> (s v, m/s)`. A purely visual estimator (M1) therefore has arbitrary scale and may
settle in the wrong solution. With an IMU, `w` is measured, which removes the two-fold ambiguity.

### 2.4 Robust fit and compression

Stacked constraints `A theta = b + noise` are solved by iteratively reweighted least squares
(Huber [huber1964], then Tukey biweight with MAD scale). Rows with `|r| < 2.5 sigma_MAD` are inliers. A QR factorisation of the inlier
rows `A = Q R` yields the compressed measurement `z = Q^T b`:

```
|| b - A theta ||^2 = || z - R theta ||^2 + const.                              (5)
```

A filter update with `(R, z)` is algebraically identical to one with all inlier rows, at the cost of 8 rows.
Weakly constrained directions of `theta` have small rows in `R`, so geometric degeneracy
automatically yields little information rather than a wild parameter value.

## 3. Quantities that must not be confused

| Quantity | Symbol | Observable from |
|---|---|---|
| Optical flow | `u` | events (normal component only, locally) |
| Angular velocity | `w` | gyroscope (biased); events |
| Linear velocity over depth | `v m^T` | events |
| Metric linear velocity | `v` | events **and** accelerometer, under sufficient acceleration |
| Orientation | `R` | gravity (roll, pitch); yaw only relative |
| Position | `p` | relative only; drifts without a map or GPS |

**Plane prior.** Real scenes are not one plane, so `m` follows a Gauss-Markov process that reverts with time constant `tau` to
`m_0 = (0, 0, rho_0)`, where `1/rho_0` is a typical viewing distance of the platform, declared before evaluation. Noise is proportional to `rho_0`.
Without reversion, `m -> 0` is an absorbing state: vision then no longer constrains speed and the scale runs away. This happened during
development. The price is a scale bias towards the prior whenever acceleration carries too little information.

**Metric scale.** `v m^T` fixes `v` up to scale; accelerometer integration gives metric changes of `v`. Scale becomes
observable when the acceleration is non-zero and is unobservable at constant velocity
[weiss2012onboard, bloesch2015rovio]. Camera motion equals robot motion only after applying the lever arm between the two.

## 4. Inertial model

```
a_m = R_wi^T (a_w - g_w) + b_a + n_a,     g_w = (0, 0, -9.81)
w_m = w + b_g + n_g
```

An accelerometer at rest measures `+9.81` upwards (specific force). The nominal state
`x = (p, v, R, b_a, b_g, m)` is propagated with zero-order hold (`imu/propagation.py`):

```
a = R (a_m - b_a) + g,  w = w_m - b_g
p <- p + v dt + a dt^2/2,   v <- v + a dt,   R <- R Exp(w dt)
m <- m + dt ( m x w_c + m (m . v_c) - (m - m_0)/tau )                         (6)
```

*Derivation of the last line.* For the plane `n . X = d`: `dn/dt = -w x n` and `dd/dt = -n . v`; with `m = n/d`,
`dm/dt = -w x m + m (m . v)`. Moving toward the plane (`m . v > 0`) increases inverse distance.

**Drift.** A constant accelerometer bias `b` gives position error `b t^2/2`; a tilt error `e` leaks gravity and gives
`g e t^2/2`; a gyroscope bias `b_g` gives `g b_g t^3/6`. *Example:* `b = 0.05 m/s^2` for 10 s yields 2.5 m; a 0.5° tilt gives
0.0086 x 9.81 x 50 = 4.3 m. No filter tuning can prevent this without external information.

## 5. Error-state Kalman filter

The error `dx = (dp, dv, dth, dba, dbg, dm)` is 18-dimensional with `R = R_hat Exp(dth)`
[sola2017quaternion, forster2017preintegration]. Linearising (6):

```
dv'  = -R [a_m - b_a]_x dth - R dba
dth' = -[w]_x dth - dbg
dm'  = ( -[w_c]_x + (m.v_c - 1/tau) I + m v_c^T ) dm + m m^T R_ci R^T dv
       + m m^T R_ci [R^T v]_x dth - [m]_x R_ci dbg
P <- F P F^T + Q
```

`F` is checked against finite differences in `tests/test_estimation.py`.

**Measurement.** With `w_c = R_ci (w_mean - b_g)` and `v_c = R_ci R^T v`:

```
r = ( z - R_vis theta(w_c, v_c, m) ) / sigma_k,    H = R_vis dtheta/dx / sigma_k
S = H P H^T + I,   K = P H^T S^-1,   dx = K r
P <- (I - K H) P (I - K H)^T + K K^T          (Joseph form: symmetric, positive definite)
NIS = r^T S^-1 r  ~ chi2(8) if the model is correct                            (7)
```

The visual window spans `[t0, t1]`; the state is evaluated at its centre and the gyroscope is averaged over it,
so output latency is at least half a window. Because `v m^T` is bilinear, the update is relinearised once
(iterated EKF).

**Worked scalar example.** Prior variance 4, unit measurement noise, innovation 2: `K = 4/5`, state change 1.6, posterior variance
0.8. If the measurement variance is 16 instead, `K = 0.2`, change 0.4, posterior variance 3.2: a larger `R` means less
influence *and* less claimed certainty.

**Innovation gate (M3).** Reject when `NIS > chi2_{0.99}(8) = 20.09`. A plain gate can lock out permanently once the *prediction* is wrong. After
`max_rejects` consecutive rejections the filter therefore declares a lock-out: the plane returns to its prior, velocity variance is reopened to `1/rho_0^2`,
tilt variance is increased, and the gate is suspended until ten consecutive innovations are consistent. While suspended, a measurement that still fails
the gate is (i) inflated until its NIS is about the threshold (bounded influence) and (ii) applied as a *consider* (Schmidt) update that
corrects position, velocity and plane but not tilt and biases: `K_{theta,ba,bg} = 0`, for which the Joseph form remains valid. Resetting the plane matters because only
`v m^T` is visible: a wrong split between speed and distance cannot be repaired by more flow. The remaining weakness is a *long* stretch of consistently wrong
vision, which the recovery logic will eventually believe.

**Inertial gaps.** Gaps longer than 5 ms are bridged with the mean of the last 50 ms instead of holding one sample, which would extend a single vibration reading.

## 6. Adaptive visual noise

Fixed-noise fusion uses one `sigma` for every flow constraint. The adaptive model uses `sigma_k^2 = gamma_k sigma^2` with

```
gamma_k = clip( prod_i q_i^(-2 beta), gamma_min, gamma_max )                    (8)

q_density  = sqrt(N_k / N_ref)              q_residual = s_ref / s_k
q_inliers  = rho_k / rho_ref                q_coverage = c_k / c_ref
q_temporal = sqrt( 2 d_ref / (d_ref + d_k) )
```

`N` constraints, `s` robust residual scale (px/s), `rho` inlier ratio, `c` image coverage, `d` RMS change of the fitted flow field since the last
processed window. References are development-set medians and need **no ground truth**.

Properties (each has a test): `gamma = 1` at the reference; monotone in every indicator; `beta = 0` is exactly the
fixed-noise filter; `gamma` is a bounded positive scalar, so the implied covariance stays positive definite and cannot
inflate without limit. Equation (5) already lets information grow with `N` and shrink with degeneracy, so the indicators act *in addition* to
geometry; whether that helps is an empirical question.

*Adaptation versus rejection.* The gate (7) uses the **innovation** and makes a binary decision; (8) uses only
**properties of the measurement itself** and acts continuously. As a classical comparator we also implement innovation-based
adaptive estimation (IAE) [mehra1970, mohamed1999adaptive], which matches the empirical innovation magnitude over a sliding window.

**Why (8) can fail.** Indicators measure *precision*, not *bias*. A moving object covering the image, or a non-planar scene fitted by a wrong plane, can
produce a dense, consistent, low-residual and *wrong* fit. Conversely fast motion raises the residual in px/s although relative accuracy is unchanged.

**Outages.** Without visual updates the filter integrates the IMU: uncertainty grows and the error grows as in Section 4.
Adaptation has nothing to adapt during an outage; it can only affect the quality of the bias and tilt estimates at its start and the recovery after it.

## 7. Uncertainty evaluation

For camera-frame velocity error `e` with claimed covariance `P_v`, `NEES = e^T P_v^-1 e ~ chi2(3)` for a consistent
filter [barshalom2001]. Coverage at level `q` is the fraction of samples with `NEES <= chi2_q(3)`. Coverage below `q` is over-confidence. Because
consecutive windows share information, `sigma` is an *effective* noise parameter, not the physical noise of one plane fit.

## 8. Implementation map

| Concept | Code | Test |
|---|---|---|
| Eq. (1) | `optical_flow/plane_fitting.py` | `test_flow.py` |
| Eq. (3)-(5) | `geometry/planar_motion.py` | `test_geometry.py` |
| Eq. (6), `F`, `Q` | `imu/propagation.py` | `test_estimation.py` |
| Eq. (7), gate, IAE | `fusion/eskf.py` | `test_estimation.py` |
| Eq. (8) | `uncertainty/reliability.py` | `test_estimation.py` |
| M1 | `estimation/visual_only.py` | `test_estimation.py` |
| Metrics | `evaluation/metrics.py` | `test_metrics.py` |
