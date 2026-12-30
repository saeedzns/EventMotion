"""Run the evaluation plan in ``configs/benchmark.yaml`` with the frozen estimator settings.

One job = one sequence, condition and replicate: it prepares the perturbed input, runs the visual front end once and
then all requested estimators on identical measurements. Finished jobs are stored as JSON and skipped on restart.

    python experiments/run_benchmark.py --out runs/confirmatory --stratum hexacopter
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from eventmotion.datasets.synthetic import make_sequence
from eventmotion.evaluation.benchmark import (
    data_root,
    frontend_cached,
    get_sequence,
    perturb_events,
    perturb_imu,
    run_estimator,
)
from eventmotion.fusion.eskf import FusionConfig
from eventmotion.optical_flow.frontend import FrontendConfig
from eventmotion.utilities.config import ROOT, config_hash, environment_info, load_config

log = logging.getLogger("benchmark")
SERIES_CONDITIONS = ("nominal", "burst", "outage_2s")
SERIES_KEYS = ("t", "v_est", "v_gt", "p_aligned", "p_gt", "vel_err", "vel_std")


def model_settings(models: dict[str, Any], name: str, rho0: float) -> FusionConfig:
    """Frozen settings of ``name``. M0 shares M3's, M5 and M4-nogate share M4's."""
    key = {"M0": "M3", "M5": "M4", "M4-nogate": "M4"}.get(name, name)
    return FusionConfig(**{**models["base"], **models["models"][key], "refs": tuple(models["refs"]),
                           "init_std": tuple(models["base"]["init_std"]), "init_inv_depth": rho0})


def synthetic_sequence(plan: dict, seed: int, texture: str, cache: Path):
    """Randomised synthetic recording; generator parameters are drawn from the frozen ranges."""
    g = plan["synthetic_generator"]
    path = cache / f"synthetic_{config_hash({**g, 'seed': seed, 'texture': texture})[:16]}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())  # written by this script only
    rng = np.random.default_rng([seed, 7])
    seq = make_sequence(texture, duration=g["duration"], seed=seed, acc_noise=g["acc_noise"], gyr_noise=g["gyr_noise"],
                        depth=float(rng.uniform(*g["depth"])), amplitude=float(rng.uniform(*g["amplitude"])))
    seq.name = f"synthetic_{texture}_{seed}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{time.time_ns()}.tmp")
    tmp.write_bytes(pickle.dumps(seq))
    tmp.replace(path)
    return seq


def build_jobs(plan: dict, strata: list[str]) -> list[dict[str, Any]]:
    """Expand the plan into jobs."""
    jobs = []
    for st in strata:
        s = plan["strata"][st]
        for seq in s["sequences"] if s["real"] else s["seeds"]:
            for r in range(plan["replicates"]):
                for cname, c in plan["conditions"].items():
                    if st in c["strata"]:
                        runs = [(m, m, {}) for m in c.get("models", plan["fusion_models"])]
                        if st == "hexacopter" and cname in plan["ablation_conditions"]:
                            runs += [(f"abl_{k}", v.get("model", "M4"), {a: b for a, b in v.items() if a != "model"})
                                     for k, v in plan["ablations"].items()]
                        jobs.append(dict(stratum=st, sequence=str(seq), condition=cname, replicate=r, spec=c, runs=runs))
                if st == "hexacopter":
                    for cname, fe in plan["frontend_ablation"].items():
                        jobs.append(dict(stratum=st, sequence=seq, condition=cname, replicate=r,
                                         spec={"group": "ablation", "frontend_full": fe},
                                         runs=[(m, m, {}) for m in ("M3", "M4")]))
    return jobs


def run_job(job: dict[str, Any], plan: dict, models: dict, cache: Path, out: Path, series: bool) -> str:
    """Execute one job and store its records."""
    key = f"{job['stratum']}__{job['sequence']}__{job['condition']}__r{job['replicate']}"
    path = out / f"{key}.json"
    if path.exists():
        return f"{key}: cached"
    tic = time.perf_counter()
    spec, r = job["spec"], job["replicate"]
    st = plan["strata"][job["stratum"]]
    rho0 = st["init_inv_depth"]
    if st["real"]:
        seq = get_sequence(job["sequence"])
    else:
        seq = synthetic_sequence(plan, int(job["sequence"]), spec.get("texture", "rich"), cache)
    fe = FrontendConfig(**(spec.get("frontend_full") or {**models["frontend"], **spec.get("frontend", {})}))
    ev = dict(spec.get("events", {}))
    if ev.get("burst"):
        ev["burst"] = plan["burst"]
    lead = 0.5 + r / plan["replicates"] * models["frontend"]["window"]
    tag = {"events": ev, "seed": r if ev else 0}
    vis = frontend_cached(perturb_events(seq, ev, r) if ev else seq, fe, cache, tag, lead)
    seq = replace(seq, events=seq.events[:0])  # estimators below never need raw events
    if spec.get("imu"):
        seq = perturb_imu(seq, spec["imu"], r)
    if stride := spec.get("stride"):
        vis = replace(vis, valid=vis.valid & (np.arange(len(vis)) % stride == r % stride))
    records, arrays = [], {}
    for label, model, override in job["runs"]:
        cfg = replace(model_settings(models, model, rho0), **({k: tuple(v) if isinstance(v, list) else v
                                                              for k, v in override.items()}))
        rec = dict(stratum=job["stratum"], sequence=seq.name, condition=job["condition"], group=spec["group"],
                   replicate=r, model=label, synthetic=seq.synthetic, error="")
        try:
            m, s, traj = run_estimator(seq, vis, model, cfg, time_offset=spec.get("time_offset", 0.0),
                                       outage=spec.get("outage"))
            rec |= m | {"signal_rms": float(np.sqrt(np.mean(np.sum(seq.gt.v_cam**2, 1)))),
                        "gamma_median": float(np.nanmedian(traj.gamma)) if np.isfinite(traj.gamma).any() else None}
            if series and r == 0 and "vel_err" in s:
                for k in SERIES_KEYS:
                    if k in s:
                        arrays[f"{label}/{k}"] = np.asarray(s[k], np.float32)
                ok = (traj.t >= seq.gt.t[0]) & (traj.t <= seq.gt.t[-1])
                arrays |= {f"{label}/{k}": getattr(traj, k)[ok].astype(np.float32) for k in ("nis", "gamma", "status")}
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:  # recorded, never dropped
            rec["error"] = f"{type(e).__name__}: {e}"
            rec |= {"failure": 1.0, "diverged": 1.0, "vel_rmse": float("inf")}
            log.error("%s %s failed: %s", key, label, traceback.format_exc())
        records.append(rec)
    info = {"valid_fraction": float(vis.valid.mean()), "windows": len(vis), "seconds": time.perf_counter() - tic,
            "settings_hash": config_hash(models), "plan_hash": config_hash(plan)}
    if arrays:
        np.savez_compressed(out / f"{key}.npz", **arrays)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"job": info, "records": records}))
    tmp.replace(path)
    return f"{key}: {info['seconds']:.1f} s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, default=ROOT / "configs" / "benchmark.yaml")
    ap.add_argument("--models", type=Path, default=ROOT / "configs" / "models_frozen.json")
    ap.add_argument("--stratum", nargs="+", default=["hexacopter", "car", "synthetic"])
    ap.add_argument("--conditions", nargs="+", help="subset of conditions (default: all)")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "confirmatory")
    ap.add_argument("--cache", type=Path, default=data_root() / "cache")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    plan, models = load_config(a.plan), json.loads(a.models.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "environment.json").write_text(json.dumps(environment_info(), indent=1))
    jobs = [j for j in build_jobs(plan, a.stratum) if not a.conditions or j["condition"] in a.conditions]
    failed = 0
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(run_job, j, plan, models, a.cache, a.out, j["condition"] in SERIES_CONDITIONS): j for j in jobs}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                log.info("[%d/%d] %s", i, len(jobs), f.result())
            except Exception:  # report and continue; missing jobs are detected when results are frozen
                failed += 1
                log.exception("job failed: %s", {k: v for k, v in fut[f].items() if k != "spec"})
    if failed:
        raise SystemExit(f"{failed} of {len(jobs)} jobs failed")


if __name__ == "__main__":
    main()
