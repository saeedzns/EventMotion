"""Validation, filtering, windowing and controlled perturbation of event streams."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass
class Events:
    """Structure-of-arrays event stream: seconds, integer pixels and polarity in {0, 1}."""

    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    p: np.ndarray

    def __len__(self) -> int:
        return len(self.t)

    def __getitem__(self, idx) -> Events:
        return Events(self.t[idx], self.x[idx], self.y[idx], self.p[idx])


def validate_events(ev: Events, width: int, height: int) -> tuple[Events, dict[str, int]]:
    """Sort by time, drop non-finite/out-of-bounds events and normalise polarity to {0, 1}."""
    n = len(ev.t)
    if not (len(ev.x) == len(ev.y) == len(ev.p) == n):
        raise ValueError("event arrays must have equal length")
    p = (np.asarray(ev.p) > 0).astype(np.uint8)
    ok = np.isfinite(ev.t) & (ev.x >= 0) & (ev.x < width) & (ev.y >= 0) & (ev.y < height)
    disorder = int(np.sum(np.diff(ev.t) < 0)) if n > 1 else 0
    out = Events(
        np.asarray(ev.t, np.float64)[ok],
        np.asarray(ev.x)[ok].astype(np.int16),
        np.asarray(ev.y)[ok].astype(np.int16),
        p[ok],
    )
    if disorder:
        out = out[np.argsort(out.t, kind="stable")]
    return out, {"input": n, "dropped": int(n - ok.sum()), "disordered": disorder}


def normalise_timestamps(ev: Events, origin: float) -> Events:
    """Shift timestamps so that ``origin`` becomes zero."""
    return Events(ev.t - origin, ev.x, ev.y, ev.p)


def hot_pixel_mask(ev: Events, width: int, height: int, factor: float = 20.0) -> np.ndarray:
    """Boolean image of pixels firing more than ``factor`` times the active-pixel 95th percentile."""
    c = np.bincount(ev.y.astype(np.int64) * width + ev.x, minlength=width * height)
    active = c[c > 0]
    if len(active) == 0:
        return np.zeros((height, width), bool)
    return (c > factor * max(np.percentile(active, 95), 1.0)).reshape(height, width)


@njit(cache=True)
def _baf(t, x, y, w, h, dt):
    last = np.full((h + 2, w + 2), -np.inf)
    keep = np.zeros(len(t), np.bool_)
    for i in range(len(t)):
        a, b = y[i] + 1, x[i] + 1
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if (dx != 0 or dy != 0) and t[i] - last[a + dy, b + dx] <= dt:
                    keep[i] = True
        last[a, b] = t[i]
    return keep


def background_activity_filter(ev: Events, width: int, height: int, dt: float = 0.01) -> Events:
    """Keep events supported by at least one 8-neighbour event within ``dt`` seconds."""
    return ev[_baf(ev.t, ev.x, ev.y, width, height, dt)]


def window_edges(
    ev_t: np.ndarray,
    t0: float,
    t1: float,
    mode: str = "duration",
    duration: float = 0.02,
    count: int = 5000,
    min_duration: float = 0.01,
    max_duration: float = 0.05,
) -> np.ndarray:
    """Window boundaries ``(K, 2)`` in seconds.

    ``duration`` - equal time slices; ``count`` - equal event counts; ``adaptive`` - equal
    event counts with the duration clamped to ``[min_duration, max_duration]``.
    """
    if t1 <= t0:
        raise ValueError("t1 must exceed t0")
    if mode == "duration":
        e = np.arange(t0, t1 + 1e-9, duration)
        return np.stack([e[:-1], e[1:]], 1)
    if mode not in ("count", "adaptive"):
        raise ValueError(f"unknown window mode {mode!r}")
    lo, hi = (0.0, np.inf) if mode == "count" else (min_duration, max_duration)
    out, a = [], t0
    i, i_end = np.searchsorted(ev_t, [t0, t1])
    while a < t1:
        j = np.searchsorted(ev_t, a) if out else i
        k = j + count
        b = ev_t[k] if k < i_end else t1 if mode == "count" else np.inf
        b = min(max(b, a + max(lo, 1e-6)), a + hi)
        if b > t1:
            break
        out.append((a, b))
        a = b
        if k >= i_end and mode == "count":
            break
    return np.asarray(out).reshape(-1, 2)


def subsample(ev: Events, keep_fraction: float, rng: np.random.Generator) -> Events:
    """Independent (Bernoulli) event thinning."""
    if not 0 < keep_fraction <= 1:
        raise ValueError("keep_fraction must be in (0, 1]")
    return ev if keep_fraction == 1 else ev[rng.random(len(ev)) < keep_fraction]


def merge_events(a: Events, b: Events) -> Events:
    """Time-ordered union of two event streams."""
    t = np.concatenate([a.t, b.t])
    o = np.argsort(t, kind="stable")
    return Events(t[o], *(np.concatenate([getattr(a, k), getattr(b, k).astype(getattr(a, k).dtype)])[o] for k in "xyp"))


def poisson_events(
    rate_per_pixel: float, width: int, height: int, t0: float, t1: float, rng: np.random.Generator
) -> Events:
    """Spatially uniform Poisson background activity (events / pixel / s), sorted by time."""
    n = rng.poisson(rate_per_pixel * width * height * (t1 - t0))
    t = rng.uniform(t0, t1, n)
    o = np.argsort(t, kind="stable")
    return Events(t[o], *(rng.integers(0, m, n)[o] for m in (width, height, 2)))


def add_noise_events(
    ev: Events, rate_per_pixel: float, width: int, height: int, rng: np.random.Generator
) -> Events:
    """Add background activity over the whole duration of ``ev``."""
    if rate_per_pixel <= 0 or len(ev) < 2:
        return ev
    return merge_events(ev, poisson_events(rate_per_pixel, width, height, ev.t[0], ev.t[-1], rng))


def jitter_timestamps(ev: Events, sigma: float, rng: np.random.Generator) -> Events:
    """Add Gaussian timestamp jitter (s) and re-sort."""
    t = ev.t + rng.normal(0, sigma, len(ev))
    o = np.argsort(t, kind="stable")
    return Events(t[o], ev.x[o], ev.y[o], ev.p[o])


def event_rate(ev: Events, bin_s: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Bin centres (s) and event rate (events / s)."""
    if len(ev) < 2:
        return np.empty(0), np.empty(0)
    e = np.arange(ev.t[0], ev.t[-1] + bin_s, bin_s)
    h, _ = np.histogram(ev.t, e)
    return 0.5 * (e[1:] + e[:-1]), h / bin_s
