"""Synthetic planar-scene event + IMU sequences with exact ground truth.

Used for mathematical verification and controlled experiments only. Every sequence sets
``synthetic=True``; results derived from it must be labelled synthetic.
"""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

from eventmotion.datasets.sequence import GroundTruth, Sequence
from eventmotion.events.preprocessing import Events
from eventmotion.geometry.camera import Camera
from eventmotion.imu.propagation import GRAVITY


@njit(cache=True)
def _sample(tex, u, v):
    h, w = tex.shape
    u, v = u % (w - 1), v % (h - 1)
    i, j = int(v), int(u)
    a, b = v - i, u - j
    return (1 - a) * ((1 - b) * tex[i, j] + b * tex[i, j + 1]) + a * ((1 - b) * tex[i + 1, j] + b * tex[i + 1, j + 1])


@njit(cache=True)
def _simulate(tex, rays, H_all, times, thr, px_per_m, max_events):
    """Threshold-crossing event model with linear temporal interpolation (as in ESIM)."""
    h, w = rays.shape[0], rays.shape[1]
    ref, prev = np.zeros((h, w)), np.zeros((h, w))
    et, ex = np.empty(max_events), np.empty(max_events, np.int16)
    ey, ep = np.empty(max_events, np.int16), np.empty(max_events, np.uint8)
    n = 0
    for k in range(len(times)):
        M = H_all[k]
        for i in range(h):
            for j in range(w):
                x, y = rays[i, j, 0], rays[i, j, 1]
                d = M[2, 0] * x + M[2, 1] * y + M[2, 2]
                u = (M[0, 0] * x + M[0, 1] * y + M[0, 2]) / d
                v = (M[1, 0] * x + M[1, 1] * y + M[1, 2]) / d
                val = _sample(tex, u * px_per_m + 1e4, v * px_per_m + 1e4)
                if k == 0:
                    ref[i, j] = val
                else:
                    dv = val - prev[i, j]
                    c = thr[i, j]
                    while abs(val - ref[i, j]) >= c and n < max_events:
                        s = 1.0 if val > ref[i, j] else -1.0
                        ref[i, j] += s * c
                        f = (ref[i, j] - prev[i, j]) / dv if dv != 0 else 1.0
                        et[n] = times[k - 1] + min(max(f, 0.0), 1.0) * (times[k] - times[k - 1])
                        ex[n], ey[n], ep[n] = j, i, 1 if s > 0 else 0
                        n += 1
                prev[i, j] = val
    return et[:n], ex[:n], ey[:n], ep[:n]


def texture(kind: str, rng: np.random.Generator, size: int = 1024) -> np.ndarray:
    """Log-intensity texture: ``shapes`` (sparse), ``rich``, ``repetitive`` or ``stripes``."""
    img = np.full((size, size), 0.8, np.float32)
    if kind == "rich":
        for _ in range(2500):
            c = tuple(int(a) for a in rng.integers(0, size, 2))
            cv2.circle(img, c, int(rng.integers(4, 22)), float(rng.uniform(0.15, 1)), -1)
    elif kind == "shapes":
        for _ in range(150):
            c = rng.integers(0, size, 2)
            k, r = int(rng.integers(3, 6)), rng.uniform(15, 45)
            a = np.sort(rng.uniform(0, 2 * np.pi, k))
            cv2.fillPoly(img, [(c + r * np.stack([np.cos(a), np.sin(a)], 1)).astype(np.int32)], 0.2)
    elif kind == "repetitive":
        yy, xx = np.mgrid[0:size, 0:size]
        img = np.where(((xx // 32) + (yy // 32)) % 2, 0.8, 0.2).astype(np.float32)
    elif kind == "stripes":
        img = np.where((np.arange(size) // 32) % 2, 0.8, 0.2).astype(np.float32)[None].repeat(size, 0)
    else:
        raise ValueError(f"unknown texture {kind!r}")
    return np.log(cv2.GaussianBlur(img, (0, 0), 1.2)).astype(np.float64)


def make_sequence(
    kind: str = "rich", duration: float = 6.0, seed: int = 0, motion: str = "6dof", amplitude: float = 1.0,
    depth: float = 1.2, render_hz: float = 500.0, imu_hz: float = 1000.0, threshold: float = 0.2,
    acc_noise: float = 0.02, gyr_noise: float = 0.002, acc_bias=(0.05, -0.04, 0.03), gyr_bias=(0.01, -0.008, 0.005),
    noise_rate: float = 0.05, small: bool = False,
) -> Sequence:
    """Simulate a hand-held camera facing a textured wall.

    ``motion``: ``static``, ``translation``, ``rotation`` or ``6dof``. The first 0.4 s are static.
    """
    if motion not in ("static", "translation", "rotation", "6dof"):
        raise ValueError(f"unknown motion {motion!r}")
    rng = np.random.default_rng(seed)
    s = 0.5 if small else 1.0
    cam = Camera(int(240 * s), int(180 * s), 200 * s, 200 * s, 119.5 * s, 89.5 * s)
    # World: z up, wall normal +y. Camera: x right, y down, z forward. IMU axes = camera axes.
    R0 = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    f_t, f_r = rng.uniform(0.3, 1.1, (2, 3, 3))
    ph_t, ph_r = rng.uniform(0, 2 * np.pi, (2, 3, 3))
    a_t = amplitude * 0.10 * (motion in ("translation", "6dof")) * rng.uniform(0.6, 1.2, (3, 3))
    a_r = amplitude * 0.10 * (motion in ("rotation", "6dof")) * rng.uniform(0.6, 1.2, (3, 3))

    def signal(t, a, f, ph):
        ramp = np.clip((t - 0.4) / 1.0, 0, 1)
        ramp = ramp**3 * (10 - 15 * ramp + 6 * ramp**2)
        w = 2 * np.pi * f
        return ramp[:, None] * np.sum(a * (np.sin(w * t[:, None, None] + ph) - np.sin(ph)), 2)

    def pose(t):
        return signal(t, a_t, f_t, ph_t), R0 @ Rotation.from_rotvec(signal(t, a_r, f_r, ph_r)).as_matrix()

    def twist(t, h=1e-4):
        (p0, R_0), (p1, R1) = pose(t - h), pose(t + h)
        _, Rm = pose(t)
        w = Rotation.from_matrix(np.einsum("nji,njk->nik", R_0, R1)).as_rotvec() / (2 * h)
        return (p1 - p0) / (2 * h), w, (p1 - 2 * pose(t)[0] + p0) / h**2, Rm

    # Event rendering: ray in camera -> wall point (x, z) at y = depth.
    te = np.arange(0, duration + 1e-9, 1 / render_hz)
    pe, Re = pose(te)
    H_all = np.empty((len(te), 3, 3))
    for k in range(len(te)):
        r = Re[k]
        d = depth - pe[k, 1]
        H_all[k] = np.stack([pe[k, 0] * r[1] + d * r[0], pe[k, 2] * r[1] + d * r[2], r[1]])
    yy, xx = np.mgrid[0 : cam.height, 0 : cam.width]
    rays = np.stack([(xx - cam.cx) / cam.fx, (yy - cam.cy) / cam.fy], 2).astype(float)
    thr = np.clip(rng.normal(threshold, 0.02, rays.shape[:2]), 0.08, None)
    et, ex, ey, ep = _simulate(texture(kind, rng), rays, H_all, te, thr, 200.0 / depth, 20_000_000)
    o = np.argsort(et, kind="stable")
    ev = Events(et[o], ex[o], ey[o], ep[o])
    if noise_rate > 0:
        from eventmotion.events.preprocessing import add_noise_events

        if len(ev) < 2:
            ev = Events(np.array([0.0, duration]), np.zeros(2, np.int16), np.zeros(2, np.int16), np.zeros(2, np.uint8))
        ev = add_noise_events(ev, noise_rate, cam.width, cam.height, rng)
    ti = np.arange(0, duration + 1e-9, 1 / imu_hz)
    _, wi, ai, Ri = twist(ti)
    f_b = np.einsum("nji,nj->ni", Ri, ai + np.array([0, 0, GRAVITY]))
    rt = np.sqrt(imu_hz)
    acc = f_b + np.asarray(acc_bias) + rng.normal(0, acc_noise * rt, f_b.shape)
    gyr = wi + np.asarray(gyr_bias) + rng.normal(0, gyr_noise * rt, wi.shape)
    tg = np.arange(0, duration + 1e-9, 1 / 200)
    vg, wg, _, Rg = twist(tg)
    gt = GroundTruth(tg, pose(tg)[0], Rg, np.einsum("nji,nj->ni", Rg, vg), wg)
    m = np.einsum("nji,j->ni", Rg, np.array([0, 1.0, 0])) / (depth - gt.p[:, 1:2])
    return Sequence(f"synthetic_{kind}_{motion}_s{seed}", cam, ev, ti, acc, gyr, gt, np.eye(3), 0.0, True,
                    {"plane_m": m, "acc_bias": np.asarray(acc_bias), "gyr_bias": np.asarray(gyr_bias)})
