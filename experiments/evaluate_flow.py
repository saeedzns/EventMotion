"""Optical-flow accuracy and indicator validity on sequences with reference depth (experiments A and RQ3).

Reference flow at each measured pixel is computed from the reference depth image and twist (rigid scene). For every
window the median flow error is stored next to the observable indicators, which shows whether the indicators
predict the actual error. Reference data is used for scoring only.

    python experiments/evaluate_flow.py --sequences indoor_flying2 indoor_flying3 --out runs/flow
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from eventmotion.evaluation.benchmark import SEQUENCES, data_root, get_sequence, perturb_events
from eventmotion.evaluation.metrics import flow_metrics
from eventmotion.optical_flow.frontend import FrontendConfig, run_frontend
from eventmotion.uncertainty.reliability import INDICATORS, covariance_multiplier, flow_change, qualities
from eventmotion.utilities.config import ROOT, load_config

MAX_DEPTH_GAP = 0.03  # s between window centre and depth image


def reference_flow(seq, depth_t, depth, px, t):
    """Reference pixel flow (px/s) at ``px`` and a validity mask; ``None`` when no depth image is close enough."""
    k = int(np.argmin(np.abs(depth_t - t)))
    if abs(depth_t[k] - t) > MAX_DEPTH_GAP:
        return None
    c = np.rint(px).astype(int)
    z = depth[k][c[:, 1].clip(0, seq.camera.height - 1), c[:, 0].clip(0, seq.camera.width - 1)].astype(float)
    xn = seq.camera.undistort(px)
    v, w = (np.array([np.interp(t, seq.gt.t, a[:, j]) for j in range(3)]) for a in (seq.gt.v_cam, seq.gt.w_cam))
    x, y = xn.T
    ok = np.isfinite(z) & (z > 0)
    iz = np.where(ok, 1 / np.where(ok, z, 1), 0)
    f = np.stack([iz * (-v[0] + x * v[2]) + x * y * w[0] - (1 + x * x) * w[1] + y * w[2],
                  iz * (-v[1] + y * v[2]) + (1 + y * y) * w[0] - x * y * w[1] - x * w[2]], 1)
    return np.einsum("nij,nj->ni", seq.camera.distort_jacobian(xn), f), ok


def job(args):
    name, label, fe, events, sel, seconds = args
    seq = get_sequence(name)
    if events:
        seq = perturb_events(seq, events, 0)
    cfg = FrontendConfig(**fe)
    t0 = seq.events.t[0] + 2.5
    vis = run_frontend(seq.events, seq.camera, cfg, t0, min(t0 + seconds, seq.events.t[-1]), keep_flow=True)
    lag = json.loads(SEQUENCES.read_text())["sequences"][name]["reference_lag"]
    with np.load(data_root() / "processed" / name / "depth.npz") as d:
        depth_t, depth = d["t"] - lag, d["depth"]
    plane = cfg.method == "plane_fit"
    P, Q, N, rows = [], [], [], []
    last = None
    for k, f in enumerate(vis.flow):
        if len(f) < 5:
            continue
        ref = reference_flow(seq, depth_t, depth, f[:, :2], 0.5 * (vis.t0[k] + vis.t1[k]))
        change = flow_change(vis.theta[k], last, seq.camera.fx) if last is not None and vis.valid[k] else np.nan
        last = vis.theta[k] if vis.valid[k] else last
        if ref is None or ref[1].sum() < 5:
            continue
        r, ok = ref
        if plane:
            err = np.abs(f[ok, 4] - (r[ok] * f[ok, 2:4]).sum(1))
            P.append(f[ok, 4])
            N.append(f[ok, 2:4])
        else:
            err = np.linalg.norm(f[ok, 2:4] - r[ok], axis=1)
            P.append(f[ok, 2:4])
        Q.append(r[ok])
        row = dict(sequence=name, frontend=label, t=vis.t0[k], median_error=float(np.median(err)),
                   ref_speed=float(np.median(np.linalg.norm(r[ok], axis=1))), density=vis.n_rows[k],
                   residual=vis.residual[k], inliers=vis.inlier_ratio[k], coverage=vis.coverage[k], temporal=change)
        if np.isfinite(change) and vis.valid[k]:
            q = qualities(float(vis.n_rows[k]), vis.residual[k], vis.inlier_ratio[k], vis.coverage[k], change,
                          np.array(sel["refs"]))
            beta = sel["models"]["M4"]["beta"]
            row["gamma"] = covariance_multiplier(q, np.ones(len(INDICATORS), bool), beta, 0.1, 100.0)
        rows.append(row)
    m = flow_metrics(np.concatenate(P), np.concatenate(Q), np.concatenate(N) if plane else None)
    m |= dict(sequence=name, frontend=label, component="normal" if plane else "full", events=json.dumps(events),
              windows=len(vis), valid=float(vis.valid.mean()), coverage=float(np.mean(vis.coverage)),
              vectors_per_window=float(np.mean([len(f) for f in vis.flow])))
    return m, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", nargs="+", required=True)
    ap.add_argument("--models", type=Path, default=ROOT / "configs" / "models_frozen.json")
    ap.add_argument("--plan", type=Path, default=ROOT / "configs" / "benchmark.yaml")
    ap.add_argument("--seconds", type=float, default=40.0, help="evaluated duration per sequence after 2.5 s")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "flow")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    sel, plan = json.loads(a.models.read_text()), load_config(a.plan)
    fes = {"selected": sel["frontend"], **plan["frontend_ablation"]}
    jobs = [(s, k, fe, {}, sel, a.seconds) for s in a.sequences for k, fe in fes.items()]
    jobs += [(s, "selected", sel["frontend"], c["events"], sel, a.seconds) for s in a.sequences
             for n, c in plan["conditions"].items() if n in ("density_0.1", "noise_5hz", "jitter_5ms")]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, jobs))
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r[0] for r in res])
    df.to_csv(a.out / "flow_summary.csv", index=False)
    win = pd.concat([pd.DataFrame(r[1]).assign(events=json.dumps(j[3])) for r, j in zip(res, jobs, strict=True)])
    win.round(5).to_csv(a.out / "flow_windows.csv", index=False)
    show = ["sequence", "frontend", "events", "epe", "median_error", "rel_error", "outliers", "angular_deg"]
    print(df[show].to_string())


if __name__ == "__main__":
    main()
