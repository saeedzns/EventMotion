"""Collect runs, compute the pre-registered statistics and write the frozen result set.

    python experiments/analyse.py --runs runs --out results/frozen

Refuses to overwrite an existing frozen set unless ``--replace`` is given together with ``--reason``; the reason is
stored in the manifest so that a replacement is never silent.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from run_benchmark import build_jobs

from eventmotion.evaluation import statistics as st
from eventmotion.utilities.config import ROOT, file_sha256, load_config

SERIES_STEP = 4  # keep every fourth window in the published series


def load_runs(folder: Path) -> tuple[pd.DataFrame, list[dict]]:
    """All records of all finished jobs."""
    rows, jobs = [], []
    for p in sorted(folder.glob("*__r*.json")):
        d = json.loads(p.read_text())
        jobs.append(d["job"] | {"file": p.stem})
        rows += [r | {"valid_fraction": d["job"]["valid_fraction"]} for r in d["records"]]
    df = pd.DataFrame(rows)
    df["norm_error"] = st.normalised_error(df.vel_rmse, df.signal_rms)
    df["log_error"] = np.log(df.norm_error)
    # A diverged filter covers nothing: coverage 0 at the levels 50, 80, 90 and 95 % gives the maximum error.
    df.loc[(df.diverged == 1) & (df.model != "M1"), "calibration_error"] = np.mean([0.5, 0.8, 0.9, 0.95])
    return df, jobs


def per_sequence(df: pd.DataFrame, value: str) -> pd.Series:
    """Replicate mean indexed by stratum, condition, model and sequence."""
    return df.groupby(["stratum", "condition", "model", "sequence"])[value].mean()


def test_synthetic(df: pd.DataFrame, condition: str, value: str, a: str, b: str) -> dict:
    """Paired sequence-level comparison a - b on the synthetic stratum."""
    s = per_sequence(df, value)["synthetic"][condition]
    d = (s[a] - s[b]).to_numpy()
    if not np.isfinite(d).all():
        raise ValueError(f"missing {value} in {condition}")
    lo, hi = st.bootstrap_mean_ci(d)
    return dict(
        condition=condition,
        metric=value,
        a=a,
        b=b,
        n=len(d),
        mean_difference=float(d.mean()),
        ci95=[lo, hi],
        p=st.sign_flip_test(d),
        cohen_dz=st.cohen_dz(d),
        wins_a=int((d < 0).sum()),
    )


def compare_real(df: pd.DataFrame, stratum: str, condition: str, a: str, b: str) -> list[dict]:
    """Per-sequence paired log ratio with a block-bootstrap interval."""
    out = []
    g = df[(df.stratum == stratum) & (df.condition == condition)]
    for seq, d in g.groupby("sequence"):
        A, B = (d[d.model == m].sort_values("replicate") for m in (a, b))
        rec = dict(
            stratum=stratum,
            condition=condition,
            sequence=seq,
            a=a,
            b=b,
            log_ratio=float(A.log_error.mean() - B.log_error.mean()),
        )
        rec["change_percent"] = 100 * (np.exp(rec["log_ratio"]) - 1)
        ok = all(isinstance(x, list) and len(x) > 1 for x in [*A.blocks, *B.blocks])
        if ok and not (A.diverged.any() or B.diverged.any()):
            n = min(map(len, [*A.blocks, *B.blocks]))  # the last block can be missing for one window phase
            rec["log_ratio_blocks"], lo, hi = st.paired_block_ratio([x[:n] for x in A.blocks], [x[:n] for x in B.blocks])
            rec["ci95"] = [lo, hi]
        else:
            rec["ci95"] = None  # at least one diverged replicate: no interval, the capped value is reported
        out.append(rec)
    return out


def verdict_h1(rows: list[dict]) -> str:
    """Decision rule of protocol Section 6."""
    ci = [r["ci95"] for r in rows]
    if any(c is None for c in ci):
        return "not supported (diverged replicates)"
    if all(c[1] < 0 for c in ci) and np.exp(np.mean([r["log_ratio"] for r in rows])) <= 0.95:
        return "supported"
    if all(c[0] > 0 for c in ci):
        return "contradicted"
    return "not supported (inconclusive)"


def reliability(win: pd.DataFrame) -> list[dict]:
    """H6: indicators against actual flow error (selected front end, unperturbed events)."""
    w = win[(win.frontend == "selected") & (win.events == "{}")].dropna(subset=["gamma", "median_error"])
    out = []
    for seq, d in w.groupby("sequence"):
        for ind in ("gamma", "density", "residual", "inliers", "coverage", "temporal"):
            for target in ("median_error", "relative_error"):
                y = d.median_error if target == "median_error" else d.median_error / d.ref_speed.clip(lower=1.0)
                r, lo, hi = st.blocked_spearman(d[ind], y, (d.t // 5).astype(int))
                out.append(dict(sequence=seq, indicator=ind, target=target, spearman=r, ci95=[lo, hi], n=len(d)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "frozen")
    ap.add_argument("--plan", type=Path, default=ROOT / "configs" / "benchmark.yaml")
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--reason", default="")
    a = ap.parse_args()
    history = []
    if (a.out / "manifest.json").exists():
        if not (a.replace and a.reason):
            raise SystemExit("frozen results exist; use --replace with --reason to supersede them")
        old = json.loads((a.out / "manifest.json").read_text())
        history = old.get("history", []) + [
            {"created": old["created"], "superseded_because": a.reason, "runs_sha256": old["files"].get("runs.csv")}
        ]
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    plan = load_config(a.plan)
    df, jobs = load_runs(a.runs / "confirmatory")
    done = {j["file"] for j in jobs}
    planned = {
        f"{j['stratum']}__{j['sequence']}__{j['condition']}__r{j['replicate']}"
        for j in build_jobs(plan, list(plan["strata"]))
    }
    missing = sorted(planned - done)
    hashes = {k: sorted({j[k] for j in jobs}) for k in ("settings_hash", "plan_hash")}
    if missing or any(len(v) != 1 for v in hashes.values()):
        raise SystemExit(f"incomplete or mixed runs: missing={missing[:5]} hashes={hashes}")

    comparisons = []
    for strat in ("hexacopter", "car"):
        for cond in sorted(df[df.stratum == strat].condition.unique()):
            have = set(df[(df.stratum == strat) & (df.condition == cond)].model)
            for m, b in (("M4", "M3"), ("M3", "M2"), ("M3", "M0"), ("IAE", "M3"), ("M5", "M4")):
                if {m, b} <= have:
                    comparisons += compare_real(df, strat, cond, m, b)
    h1 = [
        c for c in comparisons if (c["stratum"], c["condition"], c["a"], c["b"]) == ("hexacopter", "nominal", "M4", "M3")
    ]
    tests = {
        "H1s": test_synthetic(df, "nominal", "log_error", "M4", "M3"),
        "H2": test_synthetic(df, "burst", "log_error", "M4", "M3"),
        "H3": test_synthetic(df, "nominal", "log_error", "M3", "M2"),
        "H4": test_synthetic(df, "outage_1s_short", "recovery_time_mean", "M4", "M3"),
        "H5": test_synthetic(df, "nominal", "calibration_error", "M4", "M3"),
        "H7": test_synthetic(df, "nominal", "log_error", "M3", "M0"),
    }
    adj = st.holm({k: v["p"] for k, v in tests.items()})
    for k, v in tests.items():
        v["p_holm"] = adj[k]
    win = pd.read_csv(a.runs / "flow" / "flow_windows.csv")
    stats = {
        "H1": {"verdict": verdict_h1(h1), "sequences": h1},
        "synthetic_tests": tests,
        "H6": reliability(win),
        "comparisons": comparisons,
    }

    df.drop(columns="blocks").to_csv(a.out / "runs.csv", index=False, float_format="%.6g")
    (a.out / "blocks.json").write_text(
        json.dumps(
            [
                {k: r[k] for k in ("sequence", "condition", "model", "replicate")}
                | {"mse": [float(f"{x:.5g}") for x in r["blocks"]]}
                for r in df[df.stratum != "synthetic"].to_dict("records")
                if isinstance(r["blocks"], list)
            ]
        )
    )
    (a.out / "statistics.json").write_text(json.dumps(stats, indent=1, default=float))
    shutil.copy(a.runs / "flow" / "flow_summary.csv", a.out)
    win[win.events == "{}"].round(4).to_csv(a.out / "flow_windows.csv", index=False)
    shutil.copy(a.runs / "profile" / "timing.csv", a.out)
    (a.out / "series").mkdir()
    for p in sorted((a.runs / "confirmatory").glob("*.npz")):
        if p.stem.startswith("synthetic") and not any(f"__{s}__" in p.stem for s in ("101", "102")):
            continue
        with np.load(p) as d:
            keep = {k: d[k][::SERIES_STEP] for k in d.files if not k.startswith("abl_")}
        np.savez_compressed(a.out / "series" / p.name, **keep)
    env = json.loads((a.runs / "confirmatory" / "environment.json").read_text())
    prof = json.loads((a.runs / "profile" / "environment.json").read_text())
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    files = {str(p.relative_to(a.out)): file_sha256(p) for p in sorted(a.out.rglob("*")) if p.is_file()}
    cfgs = ["configs/benchmark.yaml", "configs/models_frozen.json", "data/manifests/sequences.json"]
    failed = df[(df.failure == 1) | (df.diverged == 1)]
    manifest = {
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "status": "frozen",
        "run_commit": env["code_commit"],
        "analysis_commit": commit,
        "environment": env,
        "profiling_environment": prof,
        "configuration_sha256": {c: file_sha256(ROOT / c) for c in cfgs},
        **{k: v[0] for k, v in hashes.items()},
        "jobs": len(jobs),
        "runs": len(df),
        "runs_with_software_error": int((df.error != "").sum()),
        "diverged_runs": int(df.diverged.sum()),
        "failed_runs": len(failed),
        "excluded_runs": 0,
        "datasets": plan["strata"],
        "replicates": plan["replicates"],
        "bootstrap_seed": 0,
        "files": files,
        "history": history,
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("H1:", stats["H1"]["verdict"])
    for r in h1:
        print("  ", r)
    for k, v in tests.items():
        print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items()})


if __name__ == "__main__":
    main()
