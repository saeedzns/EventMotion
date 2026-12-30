"""Derive the frozen crop interval and reference clock lag of every sequence.

The rule is identical for all sequences and does not involve any estimator output:
start = 2.5 s before the reference speed first exceeds 0.1 m/s; if the reference is already moving when it begins,
start = 2.5 s before the end of the last quiet second (event rate below 25,000 events/s) preceding the reference,
or the first sensor sample if there is none. End = last time the reference speed exceeds 0.1 m/s.

Usage: EVENTMOTION_DATA=/path python scripts/prepare_sequences.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from eventmotion.datasets.mvsec import load_sequence
from eventmotion.evaluation.benchmark import SEQUENCES, data_root, motion_interval, reference_lag
from eventmotion.utilities.config import file_sha256, load_config


def main() -> None:
    root = data_root()
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "sequences.yaml")
    out = {}
    for name, c in cfg["sequences"].items():
        folder = root / "processed" / name
        if not folder.exists():
            print(f"{name}: not available, skipped")
            continue
        t = np.load(folder / "events_t.npy", mmap_mode="r")
        hw = c["gt_half_window"]
        seq = load_reference(folder, root / c["calibration"], hw)
        lag, res = reference_lag(seq)
        a, b = motion_interval(seq.gt)
        a, b = a - lag, b - lag
        first = max(float(t[0]), float(seq.imu_t[0]))
        last = min(float(t[-1]), float(seq.imu_t[-1]), float(seq.gt.t[-1]) - lag)
        moving = a < float(seq.gt.t[0]) - lag + 0.5
        if moving:
            edges = np.arange(first, a, 0.5)
            rate = np.diff(np.searchsorted(t, np.stack([edges, edges + 1.0], 1)), axis=1)[:, 0]
            quiet = np.flatnonzero(rate < 25_000)
            onset = edges[quiet[-1]] + 1.0 if len(quiet) else first
        else:
            onset = a
        t0, t1 = max(onset - 2.5, first + 0.05), min(b, last) - 0.05
        i, j = np.searchsorted(t, [t0, t1])
        m = (seq.gt.t - lag >= t0) & (seq.gt.t - lag <= t1)
        v = np.linalg.norm(seq.gt.v_cam[m], axis=1)
        s0 = (seq.imu_t >= t0) & (seq.imu_t < t0 + 0.5)
        out[name] = {
            **c, "t_start": round(t0, 3), "t_end": round(t1, 3), "reference_lag": round(lag, 3),
            "lag_residual": round(res, 4), "duration_s": round(t1 - t0, 2), "events": int(j - i),
            "event_rate_meps": round(float((j - i) / (t1 - t0) / 1e6), 3),
            "speed_rms": round(float(np.sqrt((v**2).mean())), 3),
            "initial_speed": round(float(v[:10].mean()), 3), "motion_onset": round(a, 3),
            "reference_starts_moving": bool(moving),
            "initial_acc_norm": round(float(np.linalg.norm(seq.acc[s0].mean(0))), 3),
            "pose_rate_hz": round(float(1 / np.median(np.diff(seq.gt.t))), 1),
            "sha256": {f: file_sha256(folder / f) for f in ("events_t.npy", "events_xyp.npy", "imu_pose.npz")},
        }
        print(name, {k: v for k, v in out[name].items() if k != "sha256"}, flush=True)
    SEQUENCES.write_text(json.dumps({"rule": __doc__.split("\n\n")[1], "sequences": out}, indent=1) + "\n")


def load_reference(folder: Path, calib: Path, half_window: float):
    """Whole-sequence IMU and reference with a token number of events."""
    t = np.load(folder / "events_t.npy", mmap_mode="r")
    mid = float(t[len(t) // 2])
    span = float(t[-1] - t[0])
    return load_sequence(folder, calib, mid, mid + 1e-3, half_window=half_window, margin=span)


if __name__ == "__main__":
    main()
