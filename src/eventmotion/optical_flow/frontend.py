"""Visual front end: events -> flow constraints -> robust planar-motion measurement per window."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
from numba import njit

from eventmotion.events.preprocessing import Events, window_edges
from eventmotion.events.representations import count_image, time_surface, update_sae, voxel_grid
from eventmotion.geometry.camera import Camera
from eventmotion.geometry.planar_motion import design_rows, fit_planar_flow
from eventmotion.optical_flow.lucas_kanade import lk_flow, to_image
from eventmotion.optical_flow.plane_fitting import fit_planes

METHODS = ("plane_fit", "lk_count", "lk_time_surface", "lk_voxel")


@dataclass
class FrontendConfig:
    """Front-end parameters (times in s, speeds in px/s)."""

    method: str = "plane_fit"
    window_mode: str = "duration"
    window: float = 0.02
    window_count: int = 5000
    max_fits: int = 1000
    radius: int = 3
    refractory: float = 0.03
    max_age: float = 0.1
    max_rms: float = 0.10
    min_points: int = 14
    min_speed: float = 5.0
    max_speed: float = 3000.0
    voxel_bins: int = 5

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown flow method {self.method!r}; choose from {METHODS}")


@dataclass
class VisualMeasurements:
    """Per-window compressed measurements and observable quality indicators.

    ``t0``/``t1`` delimit the interval whose mean motion is measured. It equals the event window
    except for tracks between count images, which cover the time between two window centres.
    ``valid`` marks windows with a successful fit. ``R``/``z`` are the compressed rows (px/s).
    """

    t0: np.ndarray
    t1: np.ndarray
    valid: np.ndarray
    R: np.ndarray
    z: np.ndarray
    theta: np.ndarray
    n_events: np.ndarray
    n_rows: np.ndarray
    inlier_ratio: np.ndarray
    residual: np.ndarray
    coverage: np.ndarray
    condition: np.ndarray
    latency: np.ndarray
    flow: list[np.ndarray] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.t0)

    def save(self, path: str | Path) -> None:
        """Store all arrays except raw flow vectors."""
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self) if f.name != "flow"})

    @classmethod
    def load(cls, path: str | Path) -> VisualMeasurements:
        """Inverse of :meth:`save`."""
        with np.load(path) as d:
            return cls(**{k: d[k] for k in d.files})


@njit(cache=True)
def _update_filtered(sae, last, t, x, y, p, refractory):
    """Update the SAE only with the first event of each burst; return the accepted mask."""
    ok = np.zeros(len(t), np.bool_)
    for i in range(len(t)):
        if t[i] - last[p[i], y[i], x[i]] > refractory:
            sae[p[i], y[i], x[i]] = t[i]
            ok[i] = True
        last[p[i], y[i], x[i]] = t[i]
    return ok


def _coverage(px: np.ndarray, w: int, h: int, nx: int = 6, ny: int = 4) -> float:
    """Fraction of a ``nx`` x ``ny`` grid containing at least two constraints."""
    c = np.bincount(
        (px[:, 1] * ny / h).astype(int).clip(0, ny - 1) * nx + (px[:, 0] * nx / w).astype(int).clip(0, nx - 1),
        minlength=nx * ny,
    )
    return float((c >= 2).mean())


def voxel_half_separation(bins: int) -> float:
    """Separation of the temporal centroids of the first and last ``bins // 2`` voxel bins.

    Expressed as a fraction of the window for a constant event rate. The outermost bins are
    half tents (weight 1/2, centroid 1/3 bin), hence the correction terms.
    """
    k = bins // 2
    centroid = (0.5 / 3 + sum(range(1, k))) / (0.5 + k - 1) / (bins - 1)
    return 1.0 - 2.0 * centroid


def run_frontend(
    ev: Events, cam: Camera, cfg: FrontendConfig, t0: float, t1: float, keep_flow: bool = False
) -> VisualMeasurements:
    """Process ``ev`` between ``t0`` and ``t1`` causally, one window at a time."""
    W, H = cam.width, cam.height
    edges = window_edges(ev.t, t0, t1, cfg.window_mode, cfg.window, cfg.window_count)
    n = len(edges)
    lut_x, lut_J = cam.lookup()
    out = VisualMeasurements(
        edges[:, 0], edges[:, 1], np.zeros(n, bool), np.zeros((n, 8, 8)), np.zeros((n, 8)), np.zeros((n, 8)),
        np.zeros(n, int), np.zeros(n, int), np.zeros(n), np.full(n, np.nan), np.zeros(n), np.full(n, np.nan),
        np.zeros(n),
    )
    sae = np.full((2, H, W), -1e9)
    last = np.full((2, H, W), -1e9)
    prev_img, prev_t = None, 0.0
    idx = np.searchsorted(ev.t, edges)
    for k in range(n):
        tic = time.perf_counter()
        w = ev[idx[k, 0] : idx[k, 1]]
        out.n_events[k] = len(w)
        a, b = edges[k]
        if cfg.method == "plane_fit":
            ok = np.flatnonzero(_update_filtered(sae, last, w.t, w.x, w.y, w.p, cfg.refractory))
            if len(ok) > cfg.max_fits:
                ok = ok[np.linspace(0, len(ok) - 1, cfg.max_fits).astype(int)]
            s = w[ok]
            f = fit_planes(sae, s.t, s.x, s.y, s.p, cfg.radius, cfg.max_age, cfg.max_rms, cfg.min_points,
                           cfg.min_speed, cfg.max_speed)
            px, e, speed = f[:, :2], f[:, 2:4], f[:, 4]
        else:
            if cfg.method == "lk_voxel":
                g = np.abs(voxel_grid(w, W, H, cfg.voxel_bins, a, b))
                img0, img1 = to_image(g[: cfg.voxel_bins // 2]), to_image(g[-(cfg.voxel_bins // 2) :])
                dt = (b - a) * voxel_half_separation(cfg.voxel_bins)
            else:
                if cfg.method == "lk_count":
                    img1 = to_image(count_image(w, W, H))
                else:
                    update_sae(sae, w.t, w.x, w.y, w.p)
                    img1 = to_image(time_surface(sae, b))
                # A count image shows edges at their mean position (window centre), a time surface at the latest (end).
                now = 0.5 * (a + b) if cfg.method == "lk_count" else b
                if cfg.method == "lk_count" and prev_img is not None:
                    # The track covers the time between two window centres, which is what the measurement describes.
                    out.t0[k], out.t1[k] = prev_t, now
                img0, dt, prev_img, prev_t = prev_img, now - prev_t, img1, now
            f = lk_flow(img0, img1, dt) if img0 is not None and len(w) else np.empty((0, 4))
            px = np.repeat(f[:, :2], 2, 0)
            e = np.tile(np.eye(2), (len(f), 1))
            speed = f[:, 2:4].ravel()
        if keep_flow:
            out.flow.append(f)
        if len(px):
            c = np.rint(px).astype(int)
            c[:, 0], c[:, 1] = c[:, 0].clip(0, W - 1), c[:, 1].clip(0, H - 1)
            J = lut_J[c[:, 1], c[:, 0]]
            # e . u_px = speed with u_px = J dx_n/dt  =>  (J^T e) . dx_n/dt = speed
            A = design_rows(lut_x[c[:, 1], c[:, 0]], np.einsum("nij,ni->nj", J, e))
            fit = fit_planar_flow(A, speed)
            out.n_rows[k] = len(px)
            if fit is not None:
                out.valid[k], out.R[k], out.z[k], out.theta[k] = True, fit.R, fit.z, fit.theta
                out.inlier_ratio[k] = fit.n_inliers / fit.n_rows
                out.residual[k], out.condition[k] = fit.residual_scale, fit.condition
                out.coverage[k] = _coverage(px[fit.inlier_mask], W, H)
        out.latency[k] = time.perf_counter() - tic
    return out
