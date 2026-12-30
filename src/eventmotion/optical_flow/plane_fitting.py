"""Normal flow from local plane fits to the surface of active events (Benosman et al., 2014).

A moving edge traces a locally planar surface ``t = t0 + g . (p - p0)`` in the space-time
domain. The inverse gradient magnitude is the speed along the edge normal, so each fit
yields one scalar constraint ``(g / |g|) . u = 1 / |g|`` on the image velocity ``u``; the
tangential component is unobservable (aperture problem).
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def fit_planes(
    sae: np.ndarray,
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    radius: int,
    max_age: float,
    max_rms: float,
    min_points: int,
    min_speed: float,
    max_speed: float,
) -> np.ndarray:
    """Fit planes at the given events.

    Returns rows ``(x, y, ex, ey, speed)``: unit normal direction in pixels and normal
    speed in px/s. A refit after discarding points beyond ``2 * rms`` provides robustness.
    """
    H, W = sae.shape[1], sae.shape[2]
    out = np.empty((len(t), 5))
    n_out = 0
    size = (2 * radius + 1) ** 2
    dx, dy, dt = np.empty(size), np.empty(size), np.empty(size)
    for i in range(len(t)):
        xi, yi = int(x[i]), int(y[i])
        if xi < radius or yi < radius or xi >= W - radius or yi >= H - radius:
            continue
        n = 0
        tc = sae[p[i], yi, xi]
        for a in range(-radius, radius + 1):
            for b in range(-radius, radius + 1):
                d = sae[p[i], yi + a, xi + b] - tc
                if abs(d) <= max_age:
                    dx[n], dy[n], dt[n] = b, a, d
                    n += 1
        gx = gy = rms = 0.0
        ok = False
        for it in range(3):
            if n < min_points:
                ok = False
                break
            mx, my, mt = dx[:n].mean(), dy[:n].mean(), dt[:n].mean()
            sxx = syy = sxy = sxt = syt = 0.0
            for k in range(n):
                u, v, s = dx[k] - mx, dy[k] - my, dt[k] - mt
                sxx += u * u
                syy += v * v
                sxy += u * v
                sxt += u * s
                syt += v * s
            det = sxx * syy - sxy * sxy
            if det < 0.05 * sxx * syy + 1e-9:
                ok = False
                break
            gx, gy = (syy * sxt - sxy * syt) / det, (sxx * syt - sxy * sxt) / det
            sse = 0.0
            for k in range(n):
                r = dt[k] - mt - gx * (dx[k] - mx) - gy * (dy[k] - my)
                sse += r * r
            rms = np.sqrt(sse / n)
            ok = True
            if it == 2:
                break
            m = 0
            for k in range(n):
                r = dt[k] - mt - gx * (dx[k] - mx) - gy * (dy[k] - my)
                if abs(r) <= 2 * rms + 1e-9:
                    dx[m], dy[m], dt[m] = dx[k], dy[k], dt[k]
                    m += 1
            if m == n:
                break
            n = m
        if not ok:
            continue
        g = np.sqrt(gx * gx + gy * gy)
        if g < 1.0 / max_speed or g > 1.0 / min_speed:
            continue
        # residual relative to the temporal extent of the plane across the patch
        if rms > max_rms * g * (2 * radius + 1):
            continue
        out[n_out, 0], out[n_out, 1] = xi, yi
        out[n_out, 2], out[n_out, 3], out[n_out, 4] = gx / g, gy / g, 1.0 / g
        n_out += 1
    return out[:n_out]
