"""Dense event representations.

All are O(N) in the number of events. Memory: count image and time surface use
``2 H W`` floats, the voxel grid ``B H W`` floats.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from eventmotion.events.preprocessing import Events


@njit(cache=True)
def _count(x, y, p, w, h):
    img = np.zeros((2, h, w), np.float32)
    for i in range(len(x)):
        img[p[i], y[i], x[i]] += 1
    return img


def count_image(ev: Events, width: int, height: int) -> np.ndarray:
    """Per-polarity event counts, shape ``(2, H, W)``."""
    return _count(ev.x, ev.y, ev.p, width, height)


@njit(cache=True)
def update_sae(sae: np.ndarray, t, x, y, p) -> None:
    """Update a per-polarity surface of active events in place with latest timestamps."""
    for i in range(len(t)):
        sae[p[i], y[i], x[i]] = t[i]


def time_surface(sae: np.ndarray, t_ref: float, tau: float = 0.03) -> np.ndarray:
    """Exponentially decayed surface ``exp(-(t_ref - sae) / tau)`` in [0, 1]."""
    return np.exp(-np.clip(t_ref - sae, 0, None) / tau).astype(np.float32)


@njit(cache=True)
def _voxel(t, x, y, p, w, h, bins, t0, t1):
    g = np.zeros((bins, h, w), np.float32)
    s = (bins - 1) / max(t1 - t0, 1e-12)
    for i in range(len(t)):
        u = (t[i] - t0) * s
        k = int(np.floor(u))
        if k < 0 or k >= bins:
            continue
        f = u - k
        sgn = 1.0 if p[i] else -1.0
        g[k, y[i], x[i]] += sgn * (1 - f)
        if k + 1 < bins:
            g[k + 1, y[i], x[i]] += sgn * f
    return g


def voxel_grid(ev: Events, width: int, height: int, bins: int, t0: float, t1: float) -> np.ndarray:
    """Signed voxel grid with bilinear temporal interpolation, shape ``(B, H, W)``."""
    return _voxel(ev.t, ev.x, ev.y, ev.p, width, height, bins, t0, t1)
