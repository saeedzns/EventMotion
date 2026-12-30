"""End-to-end run of the benchmark code on two short synthetic recordings (no dataset required, under a minute).

Checks the plumbing and a weak plausibility bound. It is not a scientific result.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
from run_benchmark import build_jobs, run_job

from eventmotion.utilities.config import ROOT, load_config


def main() -> None:
    plan = load_config(ROOT / "configs" / "benchmark.yaml")
    models = json.loads((ROOT / "configs" / "models_frozen.json").read_text())
    plan["strata"]["synthetic"]["seeds"], plan["replicates"] = [1, 2], 1
    plan["synthetic_generator"]["duration"] = 5.0
    jobs = [j for j in build_jobs(plan, ["synthetic"]) if j["condition"] == "nominal"]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for j in jobs:
            print(run_job(j, plan, models, out / "cache", out, False))
        rows = [r for p in out.glob("*.json") for r in json.loads(p.read_text())["records"]]
    df = pd.DataFrame(rows)
    df["error"] = df.vel_rmse / df.signal_rms
    t = df.pivot_table(index="model", columns="sequence", values="error")
    print(t.round(3).to_string())
    if t.isna().any().any() or t.loc["M2"].max() > 1.0:
        raise SystemExit(
            "smoke test failed: fixed-noise fusion should beat a zero-velocity guess on clean synthetic data"
        )


if __name__ == "__main__":
    main()
