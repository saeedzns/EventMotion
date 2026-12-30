"""Error-state Kalman filter fusing IMU data with compressed planar-flow measurements (M0, M2-M5)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

from eventmotion.geometry.planar_motion import theta_and_jacobian
from eventmotion.geometry.so3 import gravity_aligned_rotation, orthonormalise, skew, so3_exp
from eventmotion.imu.propagation import GRAVITY, preprocess_imu, process_noise, propagate_state, transition
from eventmotion.optical_flow.frontend import VisualMeasurements
from eventmotion.uncertainty.reliability import INDICATORS, covariance_multiplier, flow_change, qualities

CHI2_8_99 = 20.090235029663233


@dataclass
class FusionConfig:
    """Estimator configuration. Flags select the model; see :func:`model_config`.

    ``init_inv_depth`` is the typical inverse scene distance (1/m) of the platform. The plane noise
    ``plane_walk`` (1/sqrt(s)) and the last entry of ``init_std`` are relative to it, and
    ``plane_tau`` (s) is the time constant with which the plane reverts to it.
    """

    use_vision: bool = True
    gate: bool = False
    adaptive: bool = False
    innovation_adaptive: bool = False
    event_triggered: bool = False
    sigma_flow: float = 60.0
    beta: float = 0.5
    gamma_min: float = 0.1
    gamma_max: float = 100.0
    refs: tuple[float, ...] = (500.0, 20.0, 0.8, 0.9, 100.0)
    indicators: tuple[str, ...] = INDICATORS
    gate_threshold: float = CHI2_8_99
    max_rejects: int = 25
    iaw_window: int = 25
    trigger_std: float = 0.08
    trigger_max_gap: float = 0.2
    acc_noise: float = 0.02
    gyr_noise: float = 0.002
    acc_bias_walk: float = 0.002
    gyr_bias_walk: float = 0.0002
    plane_walk: float = 0.5
    plane_tau: float = 10.0
    init_seconds: float = 0.25
    init_inv_depth: float = 0.7
    init_std: tuple[float, ...] = (1e-3, 0.1, 0.03, 0.15, 0.005, 0.8)

    def __post_init__(self) -> None:
        if self.sigma_flow <= 0 or self.beta < 0 or not 0 < self.gamma_min <= 1 <= self.gamma_max:
            raise ValueError("require sigma_flow > 0, beta >= 0 and 0 < gamma_min <= 1 <= gamma_max")
        if len(self.refs) != len(INDICATORS) or min(self.refs) <= 0:
            raise ValueError("indicator references must be positive")
        if unknown := set(self.indicators) - set(INDICATORS):
            raise ValueError(f"unknown indicators {sorted(unknown)}")


@dataclass
class Trajectory:
    """Estimates at the visual window centres. Covariances are 3x3 blocks."""

    t: np.ndarray
    p: np.ndarray
    v: np.ndarray
    R: np.ndarray
    ba: np.ndarray
    bg: np.ndarray
    m: np.ndarray
    cov_v: np.ndarray
    cov_th: np.ndarray
    nis: np.ndarray
    gamma: np.ndarray
    status: np.ndarray  # 0 no measurement, 1 accepted, 2 gated, 3 skipped by the trigger
    meta: dict = field(default_factory=dict)


@njit(cache=True)
def kalman_update(
    P: np.ndarray, H: np.ndarray, r: np.ndarray, hold: tuple[int, int] = (0, 0)
) -> tuple[np.ndarray, np.ndarray, float]:
    """Joseph-form update with unit measurement noise; returns ``dx, P+, NIS``.

    States in ``hold[0]:hold[1]`` are considered but not corrected (Schmidt update); the Joseph form stays valid
    for the resulting suboptimal gain.
    """
    S = H @ P @ H.T + np.eye(len(r))
    Si = np.linalg.inv(S)
    K = P @ H.T @ Si
    K[hold[0] : hold[1]] = 0.0
    A = np.eye(P.shape[0]) - K @ H
    Pn = A @ P @ A.T + K @ K.T
    return K @ r, 0.5 * (Pn + Pn.T), r @ Si @ r


@njit(cache=True)
def _measurement_jacobian(v, R, m, w_i, R_ci):
    vb = R.T @ v
    th, Jw, Jv, Jm = theta_and_jacobian(R_ci @ w_i, R_ci @ vb, m)
    J = np.zeros((8, 18))
    J[:, 3:6] = Jv @ (R_ci @ R.T)
    J[:, 6:9] = Jv @ (R_ci @ skew(vb))
    J[:, 12:15] = -(Jw @ R_ci)
    J[:, 15:18] = Jm
    return th, J


@njit(cache=True)
def _run(
    imu_t, acc, gyr, tc, gyr_win, valid, Rz, z, theta, n_rows, resid, inl, cov, focal,
    v, R, ba, bg, m, P, R_ci, q, use_vision, gate, adaptive, iaw, triggered, sigma, beta, gmin, gmax, refs,
    enabled, gate_thr, max_rejects, iaw_n, trig_std, trig_gap, P0, rho0, rate,
):
    n = len(tc)
    o_p, o_v, o_R = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3, 3))
    o_ba, o_bg, o_m = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    o_cv, o_ct = np.zeros((n, 3, 3)), np.zeros((n, 3, 3))
    o_nis, o_g, o_s = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, np.int64)
    p = np.zeros(3)
    i, t = 0, imu_t[0]
    rejects, last_used, last_theta, have_last, recovering, streak = 0, -1e9, np.zeros(8), False, False, 0
    hist, nh = np.ones(iaw_n), 0
    for k in range(n):
        # Propagate to the window centre using zero-order-hold samples.
        while t < tc[k] - 1e-9:
            while i + 1 < len(imu_t) and imu_t[i + 1] <= t + 1e-9:
                i += 1
            t_next = min(imu_t[i + 1], tc[k]) if i + 1 < len(imu_t) else tc[k]
            t_next = min(t_next, t + 0.01)
            dt = t_next - t
            F = transition(v, R, ba, bg, m, acc[i], gyr[i], dt, R_ci, use_vision, rate)
            p, v, R, m = propagate_state(p, v, R, ba, bg, m, acc[i], gyr[i], dt, R_ci, use_vision, rho0, rate)
            P = F @ P @ F.T + process_noise(dt, q)
            t = t_next
        P = 0.5 * (P + P.T)
        if not (np.isfinite(P).all() and np.isfinite(v).all() and np.abs(P).max() < 1e12):
            o_p[k:], o_v[k:] = np.nan, np.nan  # diverged: report as failure
            for j in range(k, n):
                o_R[j] = np.eye(3)
            break
        R = orthonormalise(R)
        nm = np.sqrt(m @ m)
        if nm > 20.0:  # plane closer than 5 cm: numerically meaningless
            m = m * (20.0 / nm)
        if use_vision and valid[k]:
            std_v = np.sqrt((P[3, 3] + P[4, 4] + P[5, 5]) / 3)
            if triggered and std_v < trig_std and tc[k] - last_used < trig_gap - 1e-9:
                o_s[k] = 3
            else:
                last_used = tc[k]
                gamma = 1.0
                if adaptive:
                    ch = flow_change(theta[k], last_theta, focal) if have_last else refs[4]
                    qv = qualities(float(n_rows[k]), resid[k], inl[k], cov[k], ch, refs)
                    gamma = covariance_multiplier(qv, enabled, beta, gmin, gmax)
                last_theta, have_last = theta[k].copy(), True
                th, J = _measurement_jacobian(v, R, m, gyr_win[k] - bg, R_ci)
                if iaw:  # innovation-based scale: E[r'r] = tr(HPH') + gamma n
                    s0 = 1.0 / sigma
                    r0 = s0 * (z[k] - Rz[k] @ th)
                    H0 = s0 * (Rz[k] @ J)
                    hist[nh % iaw_n] = max((r0 @ r0 - np.trace(H0 @ P @ H0.T)) / 8.0, 0.0)
                    nh += 1
                    gamma = min(max(np.mean(hist[: min(nh, iaw_n)]), gmin), gmax)
                s = 1.0 / (sigma * np.sqrt(gamma))
                H = s * (Rz[k] @ J)
                r = s * (z[k] - Rz[k] @ th)
                dx, Pn, nis = kalman_update(P, H, r)
                o_nis[k], o_g[k] = nis, gamma
                consistent = nis <= gate_thr
                streak = streak + 1 if consistent else 0
                if streak >= 10:
                    recovering = False
                reject = gate and not consistent and not recovering
                if reject:
                    rejects += 1
                    if rejects >= max_rejects:
                        # Lock-out recovery: the prediction, not the measurement, is presumed wrong.
                        # Only v m^T is visible, so a wrong split between speed and distance cannot be
                        # repaired by further updates. The plane returns to its prior, velocity becomes
                        # unknown (one viewing distance per second), tilt is reopened, biases are kept,
                        # and the gate is suspended until ten consecutive innovations are consistent.
                        for a in range(3):
                            for j in (3 + a, 15 + a):
                                P[j, :], P[:, j] = 0.0, 0.0
                            P[3 + a, 3 + a] = 1.0 / rho0**2
                            P[6 + a, 6 + a] += P0[2]
                            P[15 + a, 15 + a] = P0[5]
                        m = np.array([0.0, 0.0, rho0])
                        reject, recovering = False, True
                        th, J = _measurement_jacobian(v, R, m, gyr_win[k] - bg, R_ci)
                        H = s * (Rz[k] @ J)
                        r = s * (z[k] - Rz[k] @ th)
                        dx, Pn, nis = kalman_update(P, H, r)
                if reject:
                    o_s[k] = 2
                else:
                    rejects = 0
                    o_s[k] = 1
                    hold = (0, 0)
                    if recovering and nis > gate_thr:
                        # Bounded influence: inflate this measurement until its NIS is about the gate, and let it
                        # correct position, velocity and plane but not tilt and biases, which must survive a bad stretch.
                        f, hold = np.sqrt(gate_thr / nis), (6, 15)
                        s, H, r = s * f, H * f, r * f
                        dx, Pn, _ = kalman_update(P, H, r, hold)
                    # One relinearisation (iterated EKF) handles the bilinear v m^T term.
                    v1, R1, m1 = v + dx[3:6], R @ so3_exp(dx[6:9]), m + dx[15:18]
                    th1, J1 = _measurement_jacobian(v1, R1, m1, gyr_win[k] - bg - dx[12:15], R_ci)
                    H1 = s * (Rz[k] @ J1)
                    r1 = s * (z[k] - Rz[k] @ th1) + H1 @ dx
                    dx, Pn, _ = kalman_update(P, H1, r1, hold)
                    p, v, R = p + dx[0:3], v + dx[3:6], R @ so3_exp(dx[6:9])
                    ba, bg, m = ba + dx[9:12], bg + dx[12:15], m + dx[15:18]
                    P = Pn
        o_p[k], o_v[k], o_R[k], o_ba[k], o_bg[k], o_m[k] = p, v, R, ba, bg, m
        o_cv[k], o_ct[k] = P[3:6, 3:6], P[6:9, 6:9]
    return o_p, o_v, o_R, o_ba, o_bg, o_m, o_cv, o_ct, o_nis, o_g, o_s


def window_mean(t: np.ndarray, x: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """Time-average of piecewise-constant samples ``x`` over windows ``[t0, t1]``."""
    c = np.vstack([np.zeros(3), np.cumsum(x[:-1] * np.diff(t)[:, None], 0)])
    cols = [np.interp(t1, t, c[:, j]) - np.interp(t0, t, c[:, j]) for j in range(3)]
    return np.stack(cols, 1) / (t1 - t0)[:, None]


def run_fusion(
    imu_t: np.ndarray, acc: np.ndarray, gyr: np.ndarray, vis: VisualMeasurements, cfg: FusionConfig,
    R_ci: np.ndarray, focal: float, time_offset: float = 0.0,
) -> Trajectory:
    """Run the filter over one sequence.

    ``R_ci`` rotates IMU into camera coordinates; ``time_offset`` is the calibrated value to
    add to visual timestamps to express them on the IMU clock. Initial orientation and
    gyroscope bias come from the first ``init_seconds`` of IMU data only; no ground truth is used.
    """
    imu_t, acc, gyr = preprocess_imu(imu_t, acc, gyr)
    t0, t1 = vis.t0 + time_offset, vis.t1 + time_offset
    tc = 0.5 * (t0 + t1)
    if len(tc) == 0 or tc[0] < imu_t[0] or not np.all(np.diff(tc) > 0):
        raise ValueError("visual windows must be increasing and start after the first IMU sample")
    start = imu_t[0]
    init = imu_t <= start + cfg.init_seconds
    if init.sum() < 3:
        raise ValueError("not enough IMU samples for initialisation")
    f0 = acc[init].mean(0)
    R = gravity_aligned_rotation(f0)
    # Magnitude mismatch at rest is attributed to bias along the vertical; a horizontal bias is
    # indistinguishable from tilt and is covered by the initial covariance.
    ba = f0 * (1.0 - GRAVITY / np.linalg.norm(f0))
    bg = np.zeros(3)
    if gyr[init].std(0).max() < 0.05 and np.linalg.norm(gyr[init].mean(0)) < 0.1:
        bg = gyr[init].mean(0)  # sensor at rest: the mean rate is the bias
    q = np.array([cfg.acc_noise, cfg.gyr_noise, cfg.acc_bias_walk, cfg.gyr_bias_walk,
                  cfg.plane_walk * cfg.init_inv_depth if cfg.use_vision else 0.0])
    std0 = np.array(cfg.init_std)
    std0[5] *= cfg.init_inv_depth
    P = np.diag(np.repeat(np.square(std0), 3))
    enabled = np.array([i in cfg.indicators for i in INDICATORS])
    resid = np.nan_to_num(vis.residual, nan=1e3)
    out = _run(
        imu_t, acc, gyr, tc, window_mean(imu_t, gyr, t0, t1), vis.valid, vis.R, vis.z, vis.theta,
        vis.n_rows.astype(float), resid, vis.inlier_ratio, vis.coverage, float(focal),
        np.zeros(3), R, ba, bg, np.array([0.0, 0.0, cfg.init_inv_depth]), P,
        np.ascontiguousarray(R_ci, dtype=float), q, cfg.use_vision, cfg.gate, cfg.adaptive, cfg.innovation_adaptive,
        cfg.event_triggered, cfg.sigma_flow, cfg.beta, cfg.gamma_min, cfg.gamma_max,
        np.asarray(cfg.refs, float), enabled, cfg.gate_threshold, cfg.max_rejects, cfg.iaw_window,
        cfg.trigger_std, cfg.trigger_max_gap, np.square(std0),
        cfg.init_inv_depth, 1.0 / cfg.plane_tau,
    )
    return Trajectory(tc, *out)
