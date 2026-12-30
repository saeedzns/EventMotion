"""Fill generated content in documents from the result files, so that no number is typed by hand.

* ``<!--key-->value<!--/-->`` holds one number of :func:`eventmotion.reporting.results.headline`;
* ``<!--table:name-->`` ... ``<!--/table-->`` holds a table built by a function of this script.

Usage: python scripts/update_numbers.py [--check]
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from eventmotion.reporting.results import (
    FRONTEND_NAMES,
    MODEL_NAMES,
    POSTHOC,
    SEQUENCE_NAMES,
    Frozen,
    efficiency_table,
    headline,
)
from eventmotion.utilities.config import ROOT

REPORTS = ("findings", "EventMotion_Research_Report", "Statistical_Analysis_Report", "EventMotion_Executive_Summary")
DOCS = ["README.md", *(f"reports/{n}.md" for n in REPORTS)]
F = Frozen()


def md(df: pd.DataFrame, index: str, fmt: str = "{:.2f}") -> str:
    """Markdown table; numbers right-aligned."""
    num = [pd.api.types.is_numeric_dtype(df[c]) for c in df]
    rows = [[index, *map(str, df.columns)], [":--", *("--:" if n else ":--" for n in num)]]
    for i, r in df.iterrows():
        rows.append([str(i), *("n/a" if n and pd.isna(v) else fmt.format(v) if n else str(v) for v, n in zip(r, num, strict=True))])
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def names(ix) -> list[str]:
    return [MODEL_NAMES.get(i, i) for i in ix]


def nominal() -> str:
    t = pd.concat([F.geo_error("hexacopter").rename(columns=SEQUENCE_NAMES),
                   F.condition_table(["nominal"], "synthetic", list(MODEL_NAMES)).T.rename(columns={"nominal": "synthetic (12)"})], axis=1)
    t = t.loc[list(MODEL_NAMES)]
    t.index = names(t.index)
    return md(t, "Model")


def car() -> str:
    t = F.geo_error("car").loc[list(MODEL_NAMES)].rename(columns=SEQUENCE_NAMES)
    t.index = names(t.index)
    return md(t, "Model")


def details() -> str:
    d = F.runs[(F.runs.stratum == "hexacopter") & (F.runs.condition == "nominal") & F.runs.model.isin(list(MODEL_NAMES))]
    d = d.assign(sequence=d.sequence.map(SEQUENCE_NAMES))
    cols = {"vel_rmse": "velocity RMSE (m/s)", "availability": "availability", "vel_dir_err_deg": "direction error (deg)",
            "rpe_trans_1s": "RPE 1 s (m)", "rpe_trans_5s": "RPE 5 s (m)", "ate_se3": "ATE (m)", "rot_drift_deg_per_min": "rotation drift (deg/min)"}
    t = d.groupby(["sequence", "model"])[list(cols)].mean().rename(columns=cols).reset_index()
    t = t.set_index("sequence")
    return md(t, "Sequence")


def sweep() -> str:
    d = F.runs[(F.runs.stratum == "hexacopter") & F.runs.model.isin(["M0", "M2", "M3", "M4", "IAE"])]
    t = np.exp(d.pivot_table(index=["group", "condition"], columns="model", values="log_error"))
    t = t.reset_index().sort_values(["group", "condition"], key=lambda c: c.replace("ablation", "Z")).set_index("condition")
    t["group"] = t.group.replace("ablation", "front end")
    return md(t.rename(columns={"group": "experiment"}), "Condition")


def textures() -> str:
    t = F.condition_table(["nominal", "burst", "outage_1s_short", "texture_shapes", "texture_repetitive", "texture_stripes"], "synthetic",
                          ["M2", "M3", "M4", "IAE"])
    return md(t, "Condition")


def h1() -> str:
    rows = {}
    for r in F.stats["H1"]["sequences"]:
        s = r["sequence"]
        n = headline(F)
        rows[SEQUENCE_NAMES[s]] = {"M3": n[f"err_M3_{s}"], "M4": n[f"err_M4_{s}"], "change": n[f"h1_change_{s}"], "95 % interval": n[f"h1_ci_{s}"]}
    return md(pd.DataFrame(rows).T, "Recording")


def tests() -> str:
    n, rows = headline(F), {}
    text = {"H1s": "error M4 vs M3, nominal", "H2": "error M4 vs M3, intermittent degradation", "H3": "error M3 vs M2, nominal",
            "H4": "recovery time M4 - M3 (s)", "H5": "calibration error M4 - M3", "H7": "error M3 vs M0, nominal"}
    better = {"H1s": -1, "H2": -1, "H3": -1, "H4": -1, "H5": -1, "H7": -1}
    for k, v in F.stats["synthetic_tests"].items():
        sig, right = v["p_holm"] < 0.05, np.sign(v["mean_difference"]) == better[k]
        rows[k] = {"comparison": text[k], "mean change": n[f"{k}_change"], "95 % interval": n[f"{k}_ci"], "first better on": f"{v['wins_a']}/{v['n']}",
                   "p": f"{v['p']:.4f}", "p (Holm)": f"{v['p_holm']:.4f}", "Cohen's d_z": f"{v['cohen_dz']:.2f}",
                   "outcome": ("supported" if right else "significant in the opposite direction") if sig else "not supported"}
    return md(pd.DataFrame(rows).T, "Id")


def calibration() -> str:
    d = F.runs[(F.runs.condition == "nominal") & F.runs.stratum.isin(["hexacopter", "synthetic"]) & F.runs.model.isin(["M2", "M3", "M4", "IAE", "M5"])]
    cols = {"coverage_50": "50 %", "coverage_80": "80 %", "coverage_90": "90 %", "coverage_95": "95 %"}
    t = (100 * d.groupby(["stratum", "model"])[list(cols)].mean()).rename(columns=cols)
    t["median NEES (ideal 2.4)"] = d.groupby(["stratum", "model"]).nees_v_median.mean()
    return md(t.reset_index().set_index("stratum"), "Data", "{:.1f}")


def factorial() -> str:
    d = pd.read_csv(POSTHOC)
    d["cell"] = d.stratum.map({"hexacopter": "real", "synthetic": "synthetic"}) + ", " + d.condition.replace("burst", "intermittent")
    d["variant"] = (d.settings.str.replace("settings_", "").str.replace("_acc_noise_", " with acc. noise ").str.replace("_sigma_", " with flow noise ")
                    .str.replace("_bias_walk_", " with bias walk ") + d.beta.map({0.0: ", adaptation off", 0.5: ", adaptation on"}))
    t = np.exp(d.pivot_table(index="variant", columns="cell", values="log_error"))
    t["coverage at 90 %, real nominal"] = d[d.cell == "real, nominal"].groupby("variant").coverage_90.mean()
    return md(t, "Settings tuned for")


def ablation() -> str:
    d = F.runs[(F.runs.stratum == "hexacopter") & F.runs.condition.isin(["nominal", "burst"])
               & (F.runs.model.str.startswith("abl_") | F.runs.model.isin(["M3", "M4"]))]
    d = d.assign(col=d.condition.replace("burst", "intermittent") + ", " + d.sequence.map(SEQUENCE_NAMES))
    return md(np.exp(d.pivot_table(index="model", columns="col", values="log_error")), "Variant")


def flow() -> str:
    t = F.flow.assign(frontend=F.flow.frontend.map(FRONTEND_NAMES), sequence=F.flow.sequence.map(SEQUENCE_NAMES),
                      events=F.flow.events.replace({"{}": "all", '{"keep": 0.1}': "10 % kept", '{"noise_rate": 5.0}': "+5 Hz/px noise",
                                                    '{"jitter": 0.005}': "5 ms jitter"}))
    cols = {"sequence": "sequence", "events": "events", "epe": "mean error (px/s)", "median_error": "median error (px/s)",
            "rel_error": "median relative error", "outliers": "outliers", "angular_deg": "angular error (deg)"}
    return md(t.set_index("frontend")[list(cols)].rename(columns=cols), "Front end")


def efficiency() -> str:
    t = efficiency_table(F).rename(columns={"latency_ms_per_s": "ms per s of data", "error_M3": "error M3", "error_M4": "error M4"})
    t["Pareto (M4)"] = t.pop("pareto_M4").map({True: "yes", False: ""})
    return md(t, "Configuration")


def reliability() -> str:
    h = pd.DataFrame(F.stats["H6"])
    h = h[h.target == "relative_error"]
    h["value"] = [f"{r.spearman:.2f} ({r.ci95[0]:.2f} to {r.ci95[1]:.2f})" for r in h.itertuples()]
    t = h.pivot(index="indicator", columns="sequence", values="value").rename(columns=SEQUENCE_NAMES)
    return md(t.loc[["gamma", "density", "residual", "inliers", "coverage", "temporal"]], "Quantity")


TABLES = {f.__name__: f for f in (nominal, car, details, sweep, textures, h1, tests, calibration, factorial, ablation, flow, efficiency, reliability)}


def render(text: str, ref: dict[str, str]) -> str:
    """Replace every marked number and table."""
    text = re.sub(r"<!--([A-Za-z0-9_.]+)-->.*?<!--/-->", lambda m: f"<!--{m[1]}-->{ref[m[1]]}<!--/-->", text)
    return re.sub(r"<!--table:(\w+)-->.*?<!--/table-->", lambda m: f"<!--table:{m[1]}-->\n\n{TABLES[m[1]]()}\n\n<!--/table-->", text, flags=re.S)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail instead of writing when something differs")
    a = ap.parse_args()
    ref, stale = headline(F), []
    for d in DOCS:
        p = ROOT / d
        if p.exists() and (new := render(old := p.read_text(), ref)) != old:
            stale.append(d)
            if not a.check:
                p.write_text(new)
    print("updated:" if not a.check else "stale:", stale or "none")
    if a.check and stale:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
