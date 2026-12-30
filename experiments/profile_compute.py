"""Measure latency, throughput, CPU utilisation and memory (experiment H, computational part).

Each front end runs alone in a fresh process on the same excerpt; OpenCV and BLAS are limited to one thread. Energy is
not measured, so no energy statement can be derived from these numbers.

    python experiments/profile_compute.py --sequence indoor_flying2 --out runs/profile
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import psutil

from eventmotion.evaluation.benchmark import get_sequence, perturb_events
from eventmotion.fusion.eskf import FusionConfig
from eventmotion.fusion.models import run_model
from eventmotion.optical_flow.frontend import FrontendConfig, run_frontend
from eventmotion.utilities.config import ROOT, environment_info, load_config


def measure(args) -> list[dict]:
    """Profile one front end and all estimators that consume it."""
    name, label, fe, keep, sel, seconds, repeats = args
    cv2.setNumThreads(1)
    proc = psutil.Process()
    seq = get_sequence(name)
    if keep < 1:
        seq = perturb_events(seq, {"keep": keep}, 0)
    cfg = FrontendConfig(**fe)
    # Start at rest, as in the evaluation: the filter assumes zero initial velocity, and the time of a run
    # that breaks down early is meaningless.
    t0 = max(seq.events.t[0], seq.imu_t[0]) + 0.5
    run_frontend(seq.events, seq.camera, cfg, t0, t0 + 1.0)  # compile
    base = proc.memory_info().rss
    lat, wall, cpu = [], [], []
    for _ in range(repeats):
        c0, w0 = sum(proc.cpu_times()[:2]), time.perf_counter()
        vis = run_frontend(seq.events, seq.camera, cfg, t0, t0 + seconds)
        wall.append(time.perf_counter() - w0)
        cpu.append(sum(proc.cpu_times()[:2]) - c0)
        lat.append(vis.latency)
    lat = 1e3 * np.concatenate(lat)
    n = int(np.sum((seq.events.t >= t0) & (seq.events.t < t0 + seconds)))
    peak = proc.memory_info().rss
    seq = replace(seq, events=seq.events[:0])
    m = (seq.imu_t >= t0 - 0.5) & (seq.imu_t <= t0 + seconds + 0.5)
    imu = tuple(a[m] for a in seq.imu)
    out = []
    for model in ("M0", "M1", "M2", "M3", "M4", "M5"):
        s = sel["models"][{"M0": "M3", "M5": "M4"}.get(model, model)]
        fc = FusionConfig(**{**sel["base"], **s, "refs": tuple(sel["refs"]), "init_std": tuple(sel["base"]["init_std"])})
        tr0 = run_model(model, imu, vis, fc, seq.R_ci, seq.camera.fx)
        if not np.isfinite(tr0.v).all():
            raise RuntimeError(f"{model} diverged during profiling of {label}; timing would be meaningless")
        tt = []
        for _ in range(5):
            w0 = time.perf_counter()
            tr = run_model(model, imu, vis, fc, seq.R_ci, seq.camera.fx)
            tt.append((time.perf_counter() - w0) / len(vis))
        out.append(dict(
            sequence=name, frontend=label, keep=keep, model=model, window_s=cfg.window, excerpt_s=seconds,
            frontend_median_ms=float(np.median(lat)), frontend_p95_ms=float(np.percentile(lat, 95)),
            frontend_p99_ms=float(np.percentile(lat, 99)), filter_ms=1e3 * float(np.median(tt)),
            events_per_s=n / float(np.median(wall)), input_events_per_s=n / seconds,
            real_time_factor=(float(np.median(wall)) + float(np.median(tt)) * len(vis)) / seconds,
            cpu_utilisation=float(np.sum(cpu) / np.sum(wall)), rss_mb=peak / 1e6, rss_increase_mb=(peak - base) / 1e6,
            updates_per_s=float((tr.status == 1).sum() / seconds), skipped=float((tr.status == 3).mean())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequence", default="indoor_flying2")
    ap.add_argument("--models", type=Path, default=ROOT / "configs" / "models_frozen.json")
    ap.add_argument("--plan", type=Path, default=ROOT / "configs" / "benchmark.yaml")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "profile")
    a = ap.parse_args()
    sel, plan = json.loads(a.models.read_text()), load_config(a.plan)
    fes = [("selected", sel["frontend"], 1.0), ("selected", sel["frontend"], 0.25), ("selected", sel["frontend"], 0.05),
           *((f"selected_{w}ms", {**sel["frontend"], "window": w / 1e3}, 1.0) for w in (30, 50, 80)
             if abs(w / 1e3 - sel["frontend"]["window"]) > 1e-6),
           *((k, fe, 1.0) for k, fe in plan["frontend_ablation"].items())]
    rows = []
    for label, fe, keep in fes:  # strictly one after another: timing must not compete for cores
        with mp.get_context("spawn").Pool(1) as pool:
            rows += pool.map(measure, [(a.sequence, label, fe, keep, sel, a.seconds, a.repeats)])[0]
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "timing.csv", index=False)
    (a.out / "environment.json").write_text(json.dumps(environment_info() | {"threads": 1}, indent=1))
    print(df[df.model == "M4"].drop(columns=["sequence", "model"]).round(3).to_string())


if __name__ == "__main__":
    main()
