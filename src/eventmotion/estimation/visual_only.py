"""M1: event-only camera motion filter with a random-walk twist (no inertial data).

State: orientation (camera to start frame), angular velocity, linear velocity and scaled
plane normal, all in camera coordinates. The product ``v m^T`` is observed but its
factorisation is not, so velocity and position have an arbitrary global scale that is set
by the inverse-depth prior.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from eventmotion.fusion.eskf import FusionConfig, Trajectory, kalman_update
from eventmotion.geometry.planar_motion import theta_and_jacobian
from eventmotion.geometry.so3 import skew, so3_exp
from eventmotion.optical_flow.frontend import VisualMeasurements


@njit(cache=True)
def _run(tc, valid, Rz, z, sigma, rho0, sm, q_w, q_v, q_m, rate):
    n = len(tc)
    o_p, o_v, o_R, o_m, o_w = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    o_cv, o_ct, o_nis = np.zeros((n, 3, 3)), np.zeros((n, 3, 3)), np.full(n, np.nan)
    p, R, w, v, m = np.zeros(3), np.eye(3), np.zeros(3), np.zeros(3), np.array([0.0, 0.0, rho0])
    P = np.zeros((12, 12))
    for a in range(3):
        P[a, a], P[3 + a, 3 + a], P[6 + a, 6 + a], P[9 + a, 9 + a] = 1e-6, 0.25, 0.25, sm**2
    I = np.eye(3)
    for k in range(n):
        if k > 0:
            dt = tc[k] - tc[k - 1]
            F = np.eye(12)
            F[0:3, 0:3] = so3_exp(-w * dt)
            F[0:3, 3:6] = dt * I
            F[9:12, 3:6] = dt * skew(m)
            F[9:12, 6:9] = dt * np.outer(m, m)
            F[9:12, 9:12] = I + dt * (-skew(w) + (m @ v - rate) * I + np.outer(m, v))
            p = p + R @ v * dt
            R = R @ so3_exp(w * dt)
            m = m + dt * (np.cross(m, w) + m * (m @ v) - rate * (m - np.array([0.0, 0.0, rho0])))
            P = F @ P @ F.T
            for a in range(3):
                P[3 + a, 3 + a] += q_w**2 * dt
                P[6 + a, 6 + a] += q_v**2 * dt
                P[9 + a, 9 + a] += (q_m * rho0) ** 2 * dt
        nm = np.sqrt(m @ m)
        if nm > 20.0:
            m = m * (20.0 / nm)
        if not (np.isfinite(P).all() and np.abs(P).max() < 1e10):  # diverged: report as failure
            o_p[k:], o_v[k:] = np.nan, np.nan
            for j in range(k, n):
                o_R[j] = np.eye(3)
            break
        if valid[k]:
            th, Jw, Jv, Jm = theta_and_jacobian(w, v, m)
            J = np.zeros((8, 12))
            J[:, 3:6], J[:, 6:9], J[:, 9:12] = Jw, Jv, Jm
            dx, P, nis = kalman_update(P, (Rz[k] @ J) / sigma, (z[k] - Rz[k] @ th) / sigma)
            R = R @ so3_exp(dx[0:3])
            w, v, m = w + dx[3:6], v + dx[6:9], m + dx[9:12]
            o_nis[k] = nis
        o_p[k], o_R[k], o_v[k], o_m[k], o_w[k] = p, R, R @ v, m, w
        o_cv[k], o_ct[k] = P[6:9, 6:9], P[0:3, 0:3]
    return o_p, o_v, o_R, o_m, o_w, o_cv, o_ct, o_nis


def run_visual_only(
    vis: VisualMeasurements, cfg: FusionConfig, twist_walk: tuple[float, float] = (8.0, 3.0), time_offset: float = 0.0
) -> Trajectory:
    """Run M1. Poses are camera poses relative to the first camera frame (arbitrary scale)."""
    tc = 0.5 * (vis.t0 + vis.t1) + time_offset
    p, v, R, m, w, cv, ct, nis = _run(
        tc, vis.valid, vis.R, vis.z, cfg.sigma_flow, cfg.init_inv_depth, cfg.init_std[5] * cfg.init_inv_depth,
        *twist_walk, cfg.plane_walk, 1.0 / cfg.plane_tau,
    )
    nan3 = np.full_like(p, np.nan)
    return Trajectory(tc, p, v, R, nan3, nan3, m, cv, ct, nis, np.ones(len(tc)), vis.valid.astype(int),
                      {"angular_velocity": w})
