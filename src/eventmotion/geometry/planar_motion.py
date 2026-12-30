"""Differential planar motion model relating camera twist, scene plane and image motion.

For camera-frame points on a plane ``m . X = 1`` (``m`` = unit normal / distance, 1/m)
observed by a camera with linear velocity ``v`` and angular velocity ``w`` (both in the
camera frame), ``dX/dt = -w x X - v = G X`` with ``G = -([w]_x + v m^T)``. The image
velocity in normalised coordinates is linear in ``G`` and invariant to ``G + c I``, so
eight parameters are observable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from eventmotion.geometry.so3 import skew


@njit(cache=True)
def flow_matrix(w: np.ndarray, v: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Matrix ``G = -([w]_x + v m^T)``."""
    return -(skew(w) + np.outer(v, m))


@njit(cache=True)
def theta_from_matrix(G: np.ndarray) -> np.ndarray:
    """Eight observable parameters of ``G`` (trace direction removed via ``G33``)."""
    return np.array(
        [G[0, 0] - G[2, 2], G[0, 1], G[0, 2], G[1, 0], G[1, 1] - G[2, 2], G[1, 2], G[2, 0], G[2, 1]]
    )


def matrix_from_theta(theta: np.ndarray) -> np.ndarray:
    """Inverse of :func:`theta_from_matrix` with the gauge ``G33 = 0``."""
    t = theta
    return np.array([[t[0], t[1], t[2]], [t[3], t[4], t[5]], [t[6], t[7], 0.0]])


def design_rows(xn: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Rows ``a`` such that ``a @ theta == e . dx/dt`` for points ``xn`` and vectors ``e``."""
    x, y = xn[:, 0], xn[:, 1]
    c3 = -(e[:, 0] * x + e[:, 1] * y)
    e1, e2 = e[:, 0], e[:, 1]
    return np.stack([e1 * x, e1 * y, e1, e2 * x, e2 * y, e2, c3 * x, c3 * y], 1)


def flow_normalised(xn: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Image velocity (normalised units / s) at points ``xn`` for flow matrix ``G``."""
    Xh = np.column_stack([xn, np.ones(len(xn))])
    d = Xh @ G.T
    return d[:, :2] - xn * d[:, 2:3]


@njit(cache=True)
def theta_and_jacobian(
    w: np.ndarray, v: np.ndarray, m: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predicted parameters and their Jacobians w.r.t. ``w``, ``v`` and ``m``."""
    th = theta_from_matrix(flow_matrix(w, v, m))
    Jw = np.zeros((8, 3))
    Jv = np.zeros((8, 3))
    Jm = np.zeros((8, 3))
    zero = np.zeros(3)
    for k in range(3):
        d = np.zeros(3)
        d[k] = 1.0
        Jw[:, k] = theta_from_matrix(flow_matrix(d, zero, zero))
        Jv[:, k] = theta_from_matrix(flow_matrix(zero, d, m))
        Jm[:, k] = theta_from_matrix(flow_matrix(zero, v, d))
    return th, Jw, Jv, Jm


@dataclass
class PlanarFit:
    """Robust fit of the planar flow parameters to one window of flow constraints.

    ``R`` (8x8 upper-triangular) and ``z`` compress all inlier rows: the least-squares
    cost equals ``|z - R theta|^2 + const``, so a filter update with unit-noise rows
    ``R`` is identical to processing every inlier constraint individually.
    """

    theta: np.ndarray
    R: np.ndarray
    z: np.ndarray
    n_rows: int
    n_inliers: int
    residual_scale: float
    condition: float
    inlier_mask: np.ndarray


def fit_planar_flow(
    A: np.ndarray, b: np.ndarray, iterations: int = 8, min_rows: int = 24, tukey: float = 4.685
) -> PlanarFit | None:
    """Iteratively reweighted (Tukey biweight, MAD scale) least squares for ``A theta = b``."""
    n = len(b)
    if n < min_rows:
        return None
    w = np.ones(n)
    col = np.sqrt((A**2).mean(0)) + 1e-12
    As = A / col
    scale = np.inf
    theta = np.zeros(8)
    for it in range(iterations):
        Aw = As * w[:, None]
        N = Aw.T @ As
        N[np.diag_indices(8)] += 1e-9 * np.trace(N) / 8
        theta = np.linalg.solve(N, Aw.T @ b)
        r = b - As @ theta
        scale = 1.4826 * np.median(np.abs(r)) + 1e-9
        if it < 3:  # Huber stage: convex, insensitive to the starting point
            w = np.minimum(1.0, 1.345 * scale / (np.abs(r) + 1e-12))
        else:
            u = np.clip(np.abs(r) / (tukey * scale), 0, 1)
            w = (1 - u**2) ** 2
    mask = np.abs(b - As @ theta) < 2.5 * scale
    k = int(mask.sum())
    if k < min_rows:
        return None
    Q, R = np.linalg.qr(A[mask])
    sv = np.linalg.svd(As[mask], compute_uv=False)
    return PlanarFit(theta / col, R, Q.T @ b[mask], n, k, float(scale), float(sv[0] / max(sv[-1], 1e-12)), mask)
