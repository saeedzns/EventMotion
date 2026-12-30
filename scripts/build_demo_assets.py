"""Extract the small event excerpts shown in the dashboard and in the representation and flow figures.

Source: MVSEC, development recording indoor_flying1 (CC BY-SA 4.0, Zhu et al. 2018). The excerpts illustrate processing;
they are not part of the evaluation. Usage: EVENTMOTION_DATA=/path python scripts/build_demo_assets.py
"""

from __future__ import annotations

import json
import sys

import numpy as np

from eventmotion.evaluation.benchmark import SEQUENCES, data_root, get_sequence
from eventmotion.optical_flow.frontend import FrontendConfig, run_frontend
from eventmotion.utilities.config import ROOT, load_config

sys.path.insert(0, str(ROOT / "experiments"))
from evaluate_flow import reference_flow  # noqa: E402

NAME, LENGTH = "indoor_flying1", 0.4


def main() -> None:
    seq = get_sequence(NAME)
    models = json.loads((ROOT / "configs" / "models_frozen.json").read_text())
    plan = load_config(ROOT / "configs" / "benchmark.yaml")
    lag = json.loads(SEQUENCES.read_text())["sequences"][NAME]["reference_lag"]
    with np.load(data_root() / "processed" / NAME / "depth.npz") as d:
        depth_t, depth = d["t"] - lag, d["depth"]
    speed = np.linalg.norm(seq.gt.v_cam, axis=1)
    t = seq.gt.t
    ok = (t > seq.events.t[0] + 5) & (t < seq.events.t[-1] - 2)
    order = np.flatnonzero(ok)[np.argsort(speed[ok])]
    starts = {
        "slow motion": t[order[len(order) // 10]],
        "typical motion": t[order[len(order) // 2]],
        "fast motion": t[order[-len(order) // 50]],
    }
    by_method = {fe["method"]: fe for fe in (models["frontend"], *plan["frontend_ablation"].values())}
    fes = {
        "count image": by_method["lk_count"],
        "time surface": by_method["lk_time_surface"],
        "voxel grid": by_method["lk_voxel"],
        "plane fit": plan["frontend_ablation"]["fe_plane_fit"],
    }
    out = {}
    for label, t0 in starts.items():
        i, j = np.searchsorted(seq.events.t, [t0, t0 + LENGTH])
        ev = seq.events[i:j]
        out[f"{label}/t"] = (ev.t - t0).astype(np.float32)
        out[f"{label}/xyp"] = np.stack([ev.x, ev.y, ev.p], 1).astype(np.uint16)
        for fe, cfg in fes.items():
            vis = run_frontend(seq.events, seq.camera, FrontendConfig(**cfg), t0 - 0.3, t0 + LENGTH, keep_flow=True)
            tc = 0.5 * (vis.t0 + vis.t1)
            for k in np.argsort(np.abs(tc - (t0 + 0.2))):  # window nearest the middle with enough vectors and depth
                f = vis.flow[k]
                r = reference_flow(seq, depth_t, depth, f[:, :2], tc[k]) if len(f) > 10 else None
                if r is not None and r[1].sum() > 10:
                    break
            keep = r[1]
            est = f[keep, 2:4] * (f[keep, 4:5] if fe == "plane fit" else 1.0)
            out[f"{label}/{fe}/flow"] = np.hstack([f[keep, :2], est, r[0][keep]]).astype(np.float32)
            out[f"{label}/{fe}/window"] = np.array([vis.t0[k] - t0, vis.t1[k] - t0], np.float32)
        out[f"{label}/info"] = np.array([t0, np.interp(t0, t, speed), len(ev) / LENGTH], np.float64)
    path = ROOT / "dashboard" / "assets" / "event_excerpts.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    print(path, f"{path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
