"""Inertial error-state propagation for the 18-dimensional filter state.

State: position ``p`` and velocity ``v`` (world, z up), orientation ``R`` (IMU to world),
accelerometer bias ``ba``, gyroscope bias ``bg`` and scaled plane normal ``m`` (camera frame).
Error order: ``dp, dv, dtheta, dba, dbg, dm``.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from eventmotion.geometry.so3 import skew, so3_exp

GRAVITY = 9.81
P, V, TH, BA, BG, M = (slice(3 * i, 3 * i + 3) for i in range(6))


@njit(cache=True)
def propagate_state(p, v, R, ba, bg, m, acc, gyr, dt, R_ci, use_plane, rho0=0.0, rate=0.0):
    """One nominal-state step with zero-order-hold IMU samples.

    The plane follows a first-order Gauss-Markov process with reversion ``rate`` (1/s) towards a
    fronto-parallel plane at inverse distance ``rho0``; ``rate=0`` gives a random walk.
    """
    a = R @ (acc - ba)
    a[2] -= GRAVITY
    w = gyr - bg
    if use_plane:
        wc, vc = R_ci @ w, R_ci @ (R.T @ v)
        prior = np.array([0.0, 0.0, rho0])
        m = m + dt * (np.cross(m, wc) + m * (m @ vc) - rate * (m - prior))
    return p + v * dt + 0.5 * a * dt * dt, v + a * dt, R @ so3_exp(w * dt), m


@njit(cache=True)
def transition(v, R, ba, bg, m, acc, gyr, dt, R_ci, use_plane=True, rate=0.0):
    """Discrete error-state transition matrix (first order in ``dt``).

    With ``use_plane=False`` (inertial-only model) the plane state is inert.
    """
    F = np.eye(18)
    w = gyr - bg
    wc, Rcw = R_ci @ w, R_ci @ R.T
    vb = R.T @ v
    vc = R_ci @ vb
    I = np.eye(3)
    F[0:3, 3:6] = dt * I
    F[3:6, 6:9] = -dt * (R @ skew(acc - ba))
    F[3:6, 9:12] = -dt * R
    F[6:9, 6:9] = so3_exp(-w * dt)
    F[6:9, 12:15] = -dt * I
    if not use_plane:
        return F
    F[15:18, 15:18] = I + dt * (-skew(wc) + (m @ vc - rate) * I + np.outer(m, vc))
    mm = np.outer(m, m)
    F[15:18, 3:6] = dt * (mm @ Rcw)
    F[15:18, 6:9] = dt * (mm @ (R_ci @ skew(vb)))
    F[15:18, 12:15] = -dt * (skew(m) @ R_ci)
    return F


@njit(cache=True)
def process_noise(dt, q):
    """Diagonal discrete process noise; ``q = (acc, gyr, acc bias, gyr bias, plane)`` densities."""
    Q = np.zeros((18, 18))
    for k in range(3):
        Q[k, k] = q[0] ** 2 * dt**3 / 3
        Q[3 + k, 3 + k] = q[0] ** 2 * dt
        Q[k, 3 + k] = Q[3 + k, k] = q[0] ** 2 * dt**2 / 2
        Q[6 + k, 6 + k] = q[1] ** 2 * dt
        Q[9 + k, 9 + k] = q[2] ** 2 * dt
        Q[12 + k, 12 + k] = q[3] ** 2 * dt
        Q[15 + k, 15 + k] = q[4] ** 2 * dt
    return Q


# Non-identity structure of ``transition``: (row, column) indices of the 3x3 blocks that differ from the identity.
_BLOCKS = np.array([[0, 1], [1, 2], [1, 3], [2, 2], [2, 4], [5, 1], [5, 2], [5, 4], [5, 5]])


@njit(cache=True)
def propagate_covariance(P: np.ndarray, F: np.ndarray, dt: float, q: np.ndarray) -> np.ndarray:
    """``F P F^T + Q`` exploiting the sparsity of :func:`transition`; the result is exactly symmetric."""
    A = P.copy()  # A = F P = P + (F - I) P
    for b in range(len(_BLOCKS)):
        r, c = 3 * _BLOCKS[b, 0], 3 * _BLOCKS[b, 1]
        for i in range(3):
            for k in range(3):
                f = F[r + i, c + k] - (1.0 if r + i == c + k else 0.0)
                for j in range(18):
                    A[r + i, j] += f * P[c + k, j]
    N = A.copy()  # N = A F^T = A + A (F - I)^T
    for b in range(len(_BLOCKS)):
        r, c = 3 * _BLOCKS[b, 0], 3 * _BLOCKS[b, 1]
        for j in range(18):
            for i in range(3):
                for k in range(3):
                    N[j, r + i] += A[j, c + k] * (F[r + i, c + k] - (1.0 if r + i == c + k else 0.0))
    for k in range(3):
        N[k, k] += q[0] ** 2 * dt**3 / 3
        N[3 + k, 3 + k] += q[0] ** 2 * dt
        N[k, 3 + k] += q[0] ** 2 * dt**2 / 2
        N[3 + k, k] += q[0] ** 2 * dt**2 / 2
        N[6 + k, 6 + k] += q[1] ** 2 * dt
        N[9 + k, 9 + k] += q[2] ** 2 * dt
        N[12 + k, 12 + k] += q[3] ** 2 * dt
        N[15 + k, 15 + k] += q[4] ** 2 * dt
    for i in range(18):
        for j in range(i):
            m = 0.5 * (N[i, j] + N[j, i])
            N[i, j] = m
            N[j, i] = m
    return N


def fill_gaps(
    t: np.ndarray, acc: np.ndarray, gyr: np.ndarray, max_gap: float = 0.005, average: float = 0.05
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bridge gaps (over ``max_gap`` and three sample intervals) with the mean of the last ``average`` seconds.

    Zero-order hold would extend a single sample, which is meaningless when it contains vibration. Causal.
    """
    if len(t) < 3:
        return t, acc, gyr
    step = float(np.median(np.diff(t)))
    g = np.flatnonzero(np.diff(t) > max(max_gap, 3 * step))
    if len(g) == 0:
        return t, acc, gyr
    first = np.searchsorted(t, t[g] - average)
    ma, mg = (np.array([x[i : j + 1].mean(0) for i, j in zip(first, g, strict=True)]) for x in (acc, gyr))
    return np.insert(t, g + 1, t[g] + step), np.insert(acc, g + 1, ma, 0), np.insert(gyr, g + 1, mg, 0)


def preprocess_imu(t: np.ndarray, acc: np.ndarray, gyr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop non-finite samples, sort, remove duplicate timestamps and bridge gaps."""
    t, acc, gyr = np.asarray(t, float), np.asarray(acc, float), np.asarray(gyr, float)
    if not (len(t) == len(acc) == len(gyr)) or acc.shape[1:] != (3,) or gyr.shape[1:] != (3,):
        raise ValueError("IMU arrays must be (N,), (N, 3), (N, 3)")
    ok = np.isfinite(t) & np.isfinite(acc).all(1) & np.isfinite(gyr).all(1)
    t, acc, gyr = t[ok], acc[ok], gyr[ok]
    t, i = np.unique(t, return_index=True)
    return fill_gaps(t, acc[i], gyr[i])
