"""Benchmark harness: sequence preparation, perturbations, cached front ends and resumable runs."""

from __future__ import annotations

import json
import logging
import os
import zlib
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from eventmotion.datasets.mvsec import load_calibration, load_sequence
from eventmotion.datasets.sequence import GroundTruth, Sequence
from eventmotion.evaluation.metrics import evaluate, recovery_time
from eventmotion.events.preprocessing import (
    add_noise_events,
    jitter_timestamps,
    merge_events,
    poisson_events,
    subsample,
)
from eventmotion.fusion.eskf import FusionConfig, Trajectory
from eventmotion.fusion.models import run_model
from eventmotion.optical_flow.frontend import FrontendConfig, VisualMeasurements, run_frontend
from eventmotion.utilities.config import ROOT, config_hash

log = logging.getLogger(__name__)
SEQUENCES = ROOT / "data" / "manifests" / "sequences.json"


def data_root() -> Path:
    """Folder with converted sequences; override with ``EVENTMOTION_DATA``."""
    return Path(os.environ.get("EVENTMOTION_DATA", ROOT / "data"))


def smoothed(t: np.ndarray, x: np.ndarray, width: float) -> np.ndarray:
    """Centred moving average of columns of ``x`` over ``width`` seconds (uniform sampling assumed)."""
    from scipy.ndimage import uniform_filter1d

    n = max(1, int(round(width / np.median(np.diff(t)))))
    return uniform_filter1d(x, n, axis=0, mode="nearest")


def reference_lag(seq: Sequence, limit: float = 0.2, step: float = 0.002) -> tuple[float, float]:
    """Delay (s) of reference poses relative to the IMU clock, and residual variance fraction.

    Found by matching gyroscope and reference angular velocity (0.4 s smoothing) about the camera axis
    with the largest gyroscope variance; weakly excited axes are dominated by reference noise. It is
    used **only** to time-shift the reference before evaluation; no estimator sees it.
    """
    t0, t1 = max(seq.gt.t[0], seq.imu_t[0]), min(seq.gt.t[-1], seq.imu_t[-1])
    t = np.arange(t0 + limit + 0.4, t1 - limit - 0.4, 0.01)
    gyr = smoothed(seq.imu_t, seq.gyr @ seq.R_ci.T, 0.4)
    axis = int(np.argmax(np.var(gyr, 0)))

    def at(tt, x, q):
        y = np.interp(q, tt, x[:, axis])
        return y - y.mean()

    lags = np.arange(-limit, limit + step / 2, step)
    imu = at(seq.imu_t, gyr, t)
    w = smoothed(seq.gt.t, seq.gt.w_cam, 0.4)
    cost = np.array([np.sum((at(seq.gt.t, w, t + d) - imu) ** 2) for d in lags]) / np.sum(imu**2)
    k = int(np.argmin(cost))
    return float(lags[k]), float(cost[k])


def shift_reference(gt: GroundTruth, lag: float) -> GroundTruth:
    """Reference with timestamps moved onto the sensor clock."""
    return replace(gt, t=gt.t - lag)


def motion_interval(gt: GroundTruth, threshold: float = 0.1, width: float = 1.0) -> tuple[float, float]:
    """First and last time at which the smoothed reference speed exceeds ``threshold`` (m/s)."""
    s = smoothed(gt.t, np.linalg.norm(gt.v_cam, axis=1)[:, None], width)[:, 0]
    i = np.flatnonzero(s > threshold)
    if len(i) == 0:
        raise ValueError("no motion found")
    return float(gt.t[i[0]]), float(gt.t[i[-1]])


@lru_cache(maxsize=2)
def get_sequence(name: str) -> Sequence:
    """Benchmark sequence cropped to its frozen interval with the reference on the sensor clock."""
    m = json.loads(SEQUENCES.read_text())["sequences"][name]
    root = data_root()
    seq = load_sequence(root / "processed" / name, root / m["calibration"], m["t_start"], m["t_end"],
                        half_window=m["gt_half_window"])
    seq.gt = shift_reference(seq.gt, m["reference_lag"])
    return seq


def perturb_events(seq: Sequence, spec: dict[str, float], seed: int) -> Sequence:
    """Apply event-stream perturbations: ``keep``, ``noise_rate`` (Hz/pixel), ``jitter`` (s), ``burst``.

    ``burst`` = ``{period, length, first, keep, noise_rate}`` degrades the stream only during periodic intervals.
    """
    if unknown := set(spec) - {"keep", "noise_rate", "jitter", "burst"}:
        raise KeyError(f"unknown event perturbation {sorted(unknown)}")
    rng = np.random.default_rng([seed, zlib.crc32(seq.name.encode())])
    ev = seq.events
    if "keep" in spec:
        ev = subsample(ev, spec["keep"], rng)
    if "noise_rate" in spec:
        ev = add_noise_events(ev, spec["noise_rate"], seq.camera.width, seq.camera.height, rng)
    if "jitter" in spec:
        ev = jitter_timestamps(ev, spec["jitter"], rng)
    if "burst" in spec:
        b = spec["burst"]
        start = ev.t[0] + b["first"]

        def inside(t):
            return (t >= start) & ((t - start) % b["period"] < b["length"])

        noise = poisson_events(b["noise_rate"], seq.camera.width, seq.camera.height, ev.t[0], ev.t[-1], rng)
        thinned = ev[~inside(ev.t) | (rng.random(len(ev)) < b["keep"])]
        ev = merge_events(thinned, noise[inside(noise.t)])
    return replace(seq, events=ev)


def perturb_imu(seq: Sequence, spec: dict[str, Any], seed: int) -> Sequence:
    """Apply IMU perturbations.

    ``acc_std``/``gyr_std``: extra white noise per sample; ``acc_bias``/``gyr_bias``: constant offset
    added along (1,1,1)/sqrt(3) after the first second (so that it is not calibrated away at rest);
    ``drop``: fraction of samples removed in blocks of 50.
    """
    if unknown := set(spec) - {"acc_std", "gyr_std", "acc_bias", "gyr_bias", "drop"}:
        raise KeyError(f"unknown IMU perturbation {sorted(unknown)}")
    rng = np.random.default_rng([seed, 1, zlib.crc32(seq.name.encode())])
    acc, gyr, t = seq.acc.copy(), seq.gyr.copy(), seq.imu_t
    late = (t > t[0] + 1.0)[:, None]
    acc += rng.normal(0, spec.get("acc_std", 0.0), acc.shape) + late * spec.get("acc_bias", 0.0) / np.sqrt(3)
    gyr += rng.normal(0, spec.get("gyr_std", 0.0), gyr.shape) + late * spec.get("gyr_bias", 0.0) / np.sqrt(3)
    keep = np.ones(len(t), bool)
    if spec.get("drop", 0) > 0:
        block = np.arange(len(t)) // 50
        dropped = rng.random(block[-1] + 1) < spec["drop"]
        dropped[:20] = False  # keep the initialisation second intact
        keep = ~dropped[block]
    return replace(seq, imu_t=t[keep], acc=acc[keep], gyr=gyr[keep])


def outage_mask(tc: np.ndarray, length: float, period: float, first: float) -> tuple[np.ndarray, np.ndarray]:
    """Mask of windows inside periodic outages and the outage end times."""
    starts = np.arange(tc[0] + first, tc[-1] - length - 2.0, period)
    m = np.zeros(len(tc), bool)
    for s in starts:
        m |= (tc >= s) & (tc < s + length)
    return m, starts + length


def frontend_cached(
    seq: Sequence, cfg: FrontendConfig, cache: Path | None, tag: dict[str, Any], lead: float = 0.5
) -> VisualMeasurements:
    """Run the front end or load it from ``cache`` (keyed by sequence, crop, configuration and perturbation).

    ``lead`` is the delay of the first window; varying it by a fraction of the window length gives replicates
    that expose the sensitivity of the filter to the arbitrary window phase.
    """
    if cfg.method == "lk_count":
        tag = {**tag, "timing": 2}  # corrected measurement interval (protocol amendment 2.0)
    key = config_hash({"seq": seq.name, "cfg": asdict(cfg), "tag": tag, "lead": lead,
                       "span": [seq.imu_t[0], seq.imu_t[-1]]})[:20]
    path = cache / f"{seq.name}_{key}.npz" if cache else None
    if path is not None and path.exists():
        return VisualMeasurements.load(path)
    t0 = max(seq.events.t[0], seq.imu_t[0]) + lead
    t1 = min(seq.events.t[-1], seq.imu_t[-1])
    vis = run_frontend(seq.events, seq.camera, cfg, t0, t1)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.npz")
        vis.save(tmp)
        tmp.replace(path)
    return vis


def block_rmse(t: np.ndarray, err: np.ndarray, t0: float, length: float = 5.0) -> list[float]:
    """Mean squared velocity error in consecutive blocks (used by the block bootstrap)."""
    out = []
    n = int((t[-1] - t0) // length)
    for k in range(n):
        s = (t >= t0 + k * length) & (t < t0 + (k + 1) * length)
        out.append(float(np.mean(np.square(err[s]))) if s.any() else float("nan"))
    return out


def run_estimator(
    seq: Sequence, vis: VisualMeasurements, model: str, base: FusionConfig, override: dict[str, Any] | None = None,
    time_offset: float = 0.0, outage: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], Trajectory]:
    """Run one estimator configuration and evaluate it."""
    ends = None
    if outage:
        m, ends = outage_mask(0.5 * (vis.t0 + vis.t1), **outage)
        if len(ends) == 0:
            raise ValueError("recording too short for the requested outages")
        vis = replace(vis, valid=vis.valid & ~m)
    traj = run_model(model, seq.imu, vis, base, seq.R_ci, seq.camera.fx, time_offset, **(override or {}))
    gt_rms = float(np.sqrt(np.mean(np.sum(seq.gt.v_cam**2, 1))))
    out, series = evaluate(traj, seq.gt, seq.R_ci, camera_frame=model == "M1", fail_velocity=gt_rms)
    out["blocks"] = block_rmse(series["t"], series["vel_err"], series["t"][0] + 2.0) if "vel_err" in series else []
    if ends is not None and "vel_err" not in series:  # diverged: never recovered
        out["recovery_time_mean"], out["n_outages"] = float(outage["period"]), float(len(ends))
    if ends is not None and "vel_err" in series:
        thr = 0.25 * gt_rms
        rec = [recovery_time(series["t"], series["vel_err"], e, thr) for e in ends]
        rec = np.minimum(rec, outage["period"])  # censored at the outage period
        ts, dur = series["t"], outage["length"]
        peak = [np.max(series["vel_err"][(ts >= e - dur) & (ts <= e + 0.05)]) for e in ends]
        out["recovery_time_mean"], out["outage_peak_error"] = float(np.mean(rec)), float(np.mean(peak))
        out["n_outages"] = float(len(ends))
    return out, series, traj


def camera_for(name: str):
    """Camera and extrinsics of a sequence."""
    m = json.loads(SEQUENCES.read_text())["sequences"][name]
    return load_calibration(data_root() / m["calibration"])
