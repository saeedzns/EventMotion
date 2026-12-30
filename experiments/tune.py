"""Development-set tuning (exploratory). Test sequences are never read here.

Only the hexacopter development sequences enter the objective; the car sequences are a stress test.

Every configuration is scored on each development sequence with three window phases (the first window starts 0, 1/3
or 2/3 of a window later). The filter is sensitive to this arbitrary choice, so a single run is a noisy score.

Stage ``frontend`` picks the front end with model M3 (the strongest non-adaptive baseline, so the choice does not
favour the proposed model). Stage ``models`` gives every model the same budget: the same random draws of the shared
noise settings, each model keeping its own best draw. M4 draws its adaptation strength within that same budget.
This stage scores the three nominal phases plus three degraded versions of the development recordings (perturbation
seeds 10 to 12, never used in the evaluation), because settings tuned on clean data alone proved brittle.

The two best front ends go through the ``models`` stage; the one with the better M3 score is used for every model.

Objective: mean of log(velocity RMSE / RMS reference speed); each run is capped at 10, which is also the value of
diverged runs.
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from eventmotion.evaluation.benchmark import SEQUENCES, frontend_cached, get_sequence, perturb_events, run_estimator
from eventmotion.fusion.eskf import FusionConfig
from eventmotion.optical_flow.frontend import FrontendConfig
from eventmotion.uncertainty.reliability import flow_change
from eventmotion.utilities.config import ROOT

PHASES = (0.0, 1 / 3, 2 / 3)
NOMINAL = [(p, {}, 0) for p in PHASES]
DEGRADED = [
    (0.0, {"keep": 0.25}, 10),
    (0.0, {"noise_rate": 5.0}, 11),
    (0.0, {"burst": {"period": 8.0, "length": 3.0, "first": 3.0, "keep": 0.05, "noise_rate": 5.0}}, 12),
]
SIGMAS = [7.5, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0]
SPACE = dict(sigma_flow=SIGMAS, acc_noise=[0.05, 0.1, 0.2, 0.4], plane_walk=[0.03, 0.1, 0.3, 1.0],
             gyr_noise=[0.003, 0.01, 0.03], acc_bias_walk=[0.001, 0.01, 0.05], plane_tau=[3.0, 10.0, 1e6],
             max_rejects=[10, 25])
BETAS = [0.125, 0.25, 0.5, 1.0]
MODELS = ("M1", "M2", "M3", "IAE", "M4")
PLANE = dict(min_points=9, max_rms=0.2)
FRONTENDS = (
    [dict(method="plane_fit", window=w, refractory=r, **PLANE) for w in (0.02, 0.03, 0.05) for r in (0.01, 0.03)]
    + [dict(method=m, window=w) for m in ("lk_count", "lk_time_surface", "lk_voxel") for w in (0.02, 0.03, 0.05, 0.08)]
)
BASE = dict(acc_noise=0.1, gyr_noise=0.003, acc_bias_walk=0.01, gyr_bias_walk=2e-4, plane_walk=1.0, plane_tau=1e6,
            init_std=(1e-3, 0.1, 0.05, 0.5, 0.01, 0.8), init_inv_depth=0.7)


def dev_sequences() -> list[str]:
    """Names of the hexacopter development sequences."""
    s = json.loads(SEQUENCES.read_text())["sequences"]
    return [k for k, v in s.items() if v["role"] == "development" and v["platform"] == "hexacopter"]


def references(vis_list, focal: float) -> tuple[float, ...]:
    """Median indicator values over development windows (no reference data involved)."""
    cat = {k: np.concatenate([getattr(v, k)[v.valid] for v in vis_list]) for k in
           ("n_rows", "residual", "inlier_ratio", "coverage")}
    ch = np.concatenate([[flow_change(a, b, focal) for a, b in zip(v.theta[v.valid][1:], v.theta[v.valid][:-1],
                                                                    strict=True)] for v in vis_list])
    return tuple(float(np.median(x)) for x in (*cat.values(), ch))


def signal_rms(seq) -> float:
    """RMS reference speed (m/s)."""
    return float(np.sqrt(np.mean(np.sum(seq.gt.v_cam**2, 1))))


def draws(n: int, seed: int = 0) -> list[dict[str, float]]:
    """Random settings; the same list is used for every model."""
    rng = np.random.default_rng(seed)
    return [{k: rng.choice(v).item() for k, v in (SPACE | {"beta": BETAS}).items()} for _ in range(n)]


def job(args) -> list[dict]:
    """Score a list of (model, settings) on one sequence, front end and window phase."""
    name, fe, cache, refs, (phase, events, seed), grid = args
    seq = get_sequence(name)
    cfg = FrontendConfig(**fe)
    noisy = perturb_events(seq, events, seed) if events else seq
    vis = frontend_cached(noisy, cfg, cache, {"events": events, "seed": seed}, 0.5 + phase * cfg.window)
    rows = []
    for i, (m, g) in enumerate(grid):
        o, _, _ = run_estimator(seq, vis, m, FusionConfig(**{**BASE, **g, **({"refs": refs} if refs else {})}))
        r = min(o["vel_rmse"] / signal_rms(seq), 10.0)
        rows.append(dict(sequence=name, phase=round(phase, 3), condition=next(iter(events), "nominal"), **fe,
                         model=m, draw=i, **g, diverged=o["diverged"],
                         vel_rmse=o["vel_rmse"], score=np.log(r), latency_ms=1e3 * float(np.median(vis.latency))))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=ROOT / "cache")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stage", choices=["frontend", "models"], required=True)
    ap.add_argument("--frontend", type=json.loads, help="JSON front-end choice for the models stage")
    ap.add_argument("--draws", type=int, default=120)
    ap.add_argument("--tag", default="", help="suffix of the output files, e.g. _lk_voxel")
    a = ap.parse_args()
    out = ROOT / "results" / "exploratory"
    names = dev_sequences()
    with ProcessPoolExecutor(a.workers) as ex:
        if a.stage == "frontend":
            grid = [("M3", dict(plane_tau=tau, sigma_flow=s)) for tau, s in itertools.product((10.0, 1e6), SIGMAS)]
            jobs = [(n, f, a.cache, None, p, grid) for f in FRONTENDS for n in names for p in NOMINAL]
            df = pd.DataFrame(sum(ex.map(job, jobs), []))
            df.to_csv(out / "tuning_frontend.csv", index=False)
            s = df.groupby(["method", "window", "refractory", "draw"], dropna=False).score.mean()
            print(s.groupby(level=[0, 1, 2], dropna=False).min().sort_values().to_string())
            return
        fe = a.frontend
        vis = [frontend_cached(get_sequence(n), FrontendConfig(**fe), a.cache, {"events": {}, "seed": 0}) for n in names]
        refs = references(vis, get_sequence(names[0]).camera.fx)
        dr = draws(a.draws)
        grid = {m: [(m, g if m == "M4" else {k: v for k, v in g.items() if k != "beta"}) for g in dr] for m in MODELS}
        jobs = [(n, fe, a.cache, refs, p, grid[m]) for n in names for p in NOMINAL + DEGRADED for m in MODELS]
        df = pd.DataFrame(sum(ex.map(job, jobs), []))
        df.to_csv(out / f"tuning_models{a.tag}.csv", index=False)
        sel = {}
        for m, d in df.groupby("model"):
            s = d.groupby("draw").score.agg(["mean", "std"]).sort_values("mean")
            i = int(s.index[0])
            sel[m] = grid[m][i][1] | {"score": float(s["mean"].iloc[0]), "draw": i}
            by = d[d.draw == i].groupby("condition").score.mean().round(2).to_dict()
            print(m, sel[m], by, "sd over runs", round(float(s["std"].iloc[0]), 3))
            print("   best five:", s["mean"].head(5).round(3).tolist(), "median:", round(float(s["mean"].median()), 3))
        (out / f"tuning_selection{a.tag}.json").write_text(json.dumps(
            {"frontend": fe, "refs": refs, "models": sel, "base": BASE, "draws": a.draws,
             "scored_on": NOMINAL + DEGRADED, "development_sequences": names}, indent=1) + "\n")


if __name__ == "__main__":
    main()
