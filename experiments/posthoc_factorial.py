"""POST-HOC diagnosis, designed after the confirmatory results were known. It is exploratory and tests no hypothesis.

M3 and M4 were tuned separately, so they differ in two ways: noise settings and adaptation. This script separates
them with a 2 x 2 design (settings of M3 or of M4, adaptation off or on) and checks which single setting explains the
failure of M4 on synthetic data. It reuses the sequences, conditions and replicates of the frozen plan.

    python experiments/posthoc_factorial.py --out results/exploratory/posthoc_factorial.csv
"""

from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from run_benchmark import run_job

from eventmotion.evaluation.benchmark import data_root
from eventmotion.utilities.config import ROOT, load_config

BETA = 0.5  # tuned value of M4


def variants(models: dict) -> list[tuple[str, str, dict]]:
    """Labelled runs; every one uses the gate."""
    s3, s4 = ({k: v for k, v in models["models"][m].items() if k != "beta"} for m in ("M3", "M4"))
    cells = {
        "settings_M3": s3,
        "settings_M4": s4,
        "settings_M4_acc_noise_0.1": {**s4, "acc_noise": 0.1},
        "settings_M4_acc_noise_0.2": {**s4, "acc_noise": 0.2},
        "settings_M4_sigma_120": {**s4, "sigma_flow": 120.0},
        "settings_M4_bias_walk_0.05": {**s4, "acc_bias_walk": 0.05},
    }
    return [(f"{k}|beta={b}", "M4", {**c, "beta": b}) for k, c in cells.items() for b in (0.0, BETA)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "exploratory" / "posthoc_factorial.csv")
    a = ap.parse_args()
    plan = load_config(ROOT / "configs" / "benchmark.yaml")
    models = json.loads((ROOT / "configs" / "models_frozen.json").read_text())
    runs, jobs = variants(models), []
    for st in ("hexacopter", "synthetic"):
        s = plan["strata"][st]
        for q in s["sequences"] if s["real"] else s["seeds"]:
            for c in ("nominal", "burst"):
                for r in range(plan["replicates"]):
                    jobs.append(dict(stratum=st, sequence=str(q), condition=c, replicate=r, runs=runs,
                                     spec=plan["conditions"][c]))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        with ProcessPoolExecutor(a.workers) as ex:
            for f in [ex.submit(run_job, j, plan, models, data_root() / "cache", out, False) for j in jobs]:
                f.result()
        rows = [x for p in sorted(out.glob("*.json")) for x in json.loads(p.read_text())["records"]]
    df = pd.DataFrame(rows)
    if (df.error != "").any():
        raise SystemExit(df.loc[df.error != "", ["sequence", "model", "error"]].to_string())
    e = np.where(df.diverged == 1, np.inf, df.vel_rmse / df.signal_rms)
    df["norm_error"] = np.minimum(np.nan_to_num(e, nan=np.inf, posinf=np.inf), 10.0)
    df["log_error"] = np.log(df.norm_error)
    df[["settings", "beta"]] = df.model.str.split(r"\|beta=", expand=True)
    cols = ["stratum", "sequence", "condition", "replicate", "settings", "beta", "norm_error", "log_error",
            "coverage_90", "gamma_median", "gated", "diverged"]
    df[cols].to_csv(a.out, index=False, float_format="%.5g")
    by = ["stratum", "condition", "beta"]
    print(np.exp(df.pivot_table(index="settings", columns=by, values="log_error")).round(2).to_string())
    print(df.pivot_table(index="settings", columns=by, values="coverage_90").round(2).to_string())
    print(df.groupby(["stratum", "sequence", "condition"]).gamma_median.median().unstack().round(2))


if __name__ == "__main__":
    main()
