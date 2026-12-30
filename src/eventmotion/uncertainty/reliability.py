"""Interpretable mapping from observable quality indicators to a covariance multiplier.

Each indicator is turned into a quality ``q`` in (0, 1] by comparing it with a reference
value (the development-set median, computed without ground truth):

* density   : number of flow constraints in the window
* geometry  : robust residual scale and inlier ratio of the planar-motion fit
* coverage  : fraction of the image containing constraints
* temporal  : change of the visually estimated flow field since the last processed window

``gamma = clip(prod_i q_i ** (-2 beta), gamma_min, gamma_max)`` multiplies the visual noise
variance. ``beta`` is the adaptation strength; ``beta = 0`` recovers fixed-noise fusion.
Because ``gamma`` is a bounded positive scalar, positive definiteness is preserved.
"""

from __future__ import annotations

import numpy as np
from numba import njit

INDICATORS = ("density", "residual", "inliers", "coverage", "temporal")


@njit(cache=True)
def flow_change(theta_a: np.ndarray, theta_b: np.ndarray, focal: float) -> float:
    """RMS difference (px/s) of two planar flow fields over a 5 x 4 grid spanning the image."""
    d = theta_a - theta_b
    s = 0.0
    for ix in range(5):
        for iy in range(4):
            x, y = -0.5 + 0.25 * ix, -0.36 + 0.24 * iy
            q = d[6] * x + d[7] * y
            u = d[0] * x + d[1] * y + d[2] - x * q
            v = d[3] * x + d[4] * y + d[5] - y * q
            s += u * u + v * v
    return focal * np.sqrt(s / 20.0)


@njit(cache=True)
def qualities(
    n_rows: float, residual: float, inlier_ratio: float, coverage: float, change: float, refs: np.ndarray
) -> np.ndarray:
    """Quality vector ordered as :data:`INDICATORS`.

    Ratios are not capped at 1, so windows better than the reference gain weight; the
    overall multiplier is bounded in :func:`covariance_multiplier`.
    """
    eps = 1e-3
    return np.array([
        np.sqrt(max(n_rows, 1.0) / refs[0]),
        refs[1] / max(residual, eps),
        max(inlier_ratio, eps) / refs[2],
        max(coverage, eps) / refs[3],
        np.sqrt((refs[4] + refs[4]) / (refs[4] + max(change, 0.0))),
    ])


@njit(cache=True)
def covariance_multiplier(
    q: np.ndarray, enabled: np.ndarray, beta: float, gamma_min: float, gamma_max: float
) -> float:
    """Bounded variance multiplier ``gamma`` for quality vector ``q``."""
    s = 0.0
    for i in range(len(q)):
        if enabled[i]:
            s -= 2.0 * beta * np.log(max(q[i], 1e-6))
    return min(max(np.exp(min(max(s, -50.0), 50.0)), gamma_min), gamma_max)
