"""Single access point to the frozen results, used by figures, dashboard, reports and consistency tests."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from eventmotion.utilities.config import ROOT, file_sha256

FROZEN = ROOT / "results" / "frozen"
POSTHOC = ROOT / "results" / "exploratory" / "posthoc_factorial.csv"
MODEL_ORDER = ["M0", "M1", "M2", "M3", "M4", "IAE", "M5"]
MODEL_NAMES = {
    "M0": "M0 inertial only",
    "M1": "M1 event only (scale-aligned)",
    "M2": "M2 fixed noise",
    "M3": "M3 fixed noise + gate",
    "M4": "M4 adaptive",
    "IAE": "IAE innovation-adaptive",
    "M5": "M5 adaptive, triggered",
}
SEQUENCE_NAMES = {
    "indoor_flying2": "indoor flying 2",
    "indoor_flying3": "indoor flying 3",
    "outdoor_day1": "outdoor day 1",
    "outdoor_night1": "outdoor night 1",
    "outdoor_night2": "outdoor night 2",
    "outdoor_night3": "outdoor night 3",
}


@dataclass
class Frozen:
    """Lazy view of a frozen result folder."""

    root: Path = FROZEN

    @cached_property
    def manifest(self) -> dict:
        """Provenance record."""
        return json.loads((self.root / "manifest.json").read_text())

    @cached_property
    def runs(self) -> pd.DataFrame:
        """One row per estimator run."""
        return pd.read_csv(self.root / "runs.csv")

    @cached_property
    def stats(self) -> dict:
        """Pre-registered statistics."""
        return json.loads((self.root / "statistics.json").read_text())

    @cached_property
    def flow(self) -> pd.DataFrame:
        """Flow accuracy per sequence and front end."""
        return pd.read_csv(self.root / "flow_summary.csv")

    @cached_property
    def windows(self) -> pd.DataFrame:
        """Per-window flow error and indicators."""
        return pd.read_csv(self.root / "flow_windows.csv")

    @cached_property
    def timing(self) -> pd.DataFrame:
        """Single-thread computing cost."""
        return pd.read_csv(self.root / "timing.csv")

    def series(self, stratum: str, sequence: str, condition: str = "nominal") -> dict[str, dict[str, np.ndarray]]:
        """Decimated time series of replicate 0, indexed by model and quantity."""
        path = self.root / "series" / f"{stratum}__{sequence}__{condition}__r0.npz"
        out: dict[str, dict[str, np.ndarray]] = {}
        with np.load(path) as d:
            for k in d.files:
                m, q = k.split("/")
                out.setdefault(m, {})[q] = d[k]
        return out

    def verify(self) -> list[str]:
        """Files whose checksum differs from the manifest, are missing, or are not listed."""
        listed = self.manifest["files"]
        bad = [f for f, h in listed.items() if not (self.root / f).exists() or file_sha256(self.root / f) != h]
        extra = (
            {str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()}
            - set(listed)
            - {"manifest.json"}
        )
        return sorted(bad) + sorted(extra)

    def geo_error(self, stratum: str, condition: str = "nominal") -> pd.DataFrame:
        """Geometric-mean normalised velocity error over replicates; models x sequences."""
        d = self.runs[(self.runs.stratum == stratum) & (self.runs.condition == condition)]
        return np.exp(d.pivot_table(index="model", columns="sequence", values="log_error"))

    def condition_table(self, conditions: list[str], stratum: str, models: list[str]) -> pd.DataFrame:
        """Geometric mean over sequences and replicates; conditions x models."""
        d = self.runs[
            (self.runs.stratum == stratum) & self.runs.condition.isin(conditions) & self.runs.model.isin(models)
        ]
        t = np.exp(d.pivot_table(index="condition", columns="model", values="log_error"))
        return t.reindex(index=conditions, columns=models)


def headline(f: Frozen) -> dict[str, str]:
    """Every number quoted in README, dashboard overview and communication material, already formatted."""
    out: dict[str, str] = {"h1_verdict": f.stats["H1"]["verdict"]}
    e = f.geo_error("hexacopter")
    for s in e.columns:
        for m in ("M0", "M2", "M3", "M4", "IAE"):
            out[f"err_{m}_{s}"] = f"{e.loc[m, s]:.2f}"
    for r in f.stats["H1"]["sequences"]:
        out[f"h1_change_{r['sequence']}"] = f"{r['change_percent']:+.0f} %"
        if r["ci95"]:
            lo, hi = (100 * (np.exp(x) - 1) for x in r["ci95"])
            out[f"h1_ci_{r['sequence']}"] = f"{lo:+.0f} % to {hi:+.0f} %"
        else:
            out[f"h1_ci_{r['sequence']}"] = "not computable (diverged replicate)"
    for k, t in f.stats["synthetic_tests"].items():
        out[f"{k}_p_holm"] = "< 0.001" if t["p_holm"] < 0.001 else f"{t['p_holm']:.3f}"
        if t["metric"] == "log_error":
            out[f"{k}_change"] = f"{100 * (np.exp(t['mean_difference']) - 1):+.0f} %"
        else:
            out[f"{k}_change"] = f"{t['mean_difference']:+.2f}"
        lo, hi = t["ci95"]
        if t["metric"] == "log_error":
            out[f"{k}_ci"] = f"{100 * (np.exp(lo) - 1):+.0f} % to {100 * (np.exp(hi) - 1):+.0f} %"
        else:
            out[f"{k}_ci"] = f"{lo:+.2f} to {hi:+.2f}"
    for st, cond in itertools.product(("hexacopter", "synthetic"), ("nominal", "burst")):
        c = f.condition_table([cond], st, ["M2", "M3", "M4", "IAE"]).iloc[0]
        for m, v in c.items():
            out[f"mean_{m}_{st}_{cond}"] = f"{v:.2f}"
        d = f.runs[(f.runs.stratum == st) & (f.runs.condition == cond)].groupby("model").coverage_90.mean()
        g = f.runs[(f.runs.stratum == st) & (f.runs.condition == cond)].groupby("model").gated.mean()
        for m in ("M3", "M4", "IAE"):
            out[f"cov90_{m}_{st}_{cond}"] = f"{100 * d[m]:.0f} %"
            out[f"gated_{m}_{st}_{cond}"] = f"{100 * g[m]:.1f} %"
    for r in f.stats["H6"]:
        if r["indicator"] == "gamma" and r["target"] == "relative_error":
            out[f"h6_{r['sequence']}"] = f"{r['spearman']:.2f}"
            out[f"h6_ci_{r['sequence']}"] = f"{r['ci95'][0]:.2f} to {r['ci95'][1]:.2f}"
    if POSTHOC.exists():
        d = pd.read_csv(POSTHOC)
        t = np.exp(d.groupby(["stratum", "condition", "settings", "beta"]).log_error.mean())
        for (st, cond, se, b), v in t.items():
            if se in ("settings_M3", "settings_M4"):
                out[f"post_{st}_{cond}_{se[-2:]}_{'on' if b else 'off'}"] = f"{v:.2f}"
    t = f.timing[(f.timing.frontend == "selected") & (f.timing.keep == 1.0) & (f.timing.model == "M4")].iloc[0]
    out["latency_median_ms"], out["latency_p99_ms"] = f"{t.frontend_median_ms:.1f}", f"{t.frontend_p99_ms:.1f}"
    out["real_time_factor"], out["filter_ms"] = f"{t.real_time_factor:.2f}", f"{t.filter_ms:.2f}"
    m = f.manifest
    out["runs"], out["failed_runs"], out["diverged_runs"] = (
        f"{m[k]:,}" for k in ("runs", "failed_runs", "diverged_runs")
    )
    return out


METHOD_NAMES = {
    "lk_count": "LK on count images",
    "lk_voxel": "LK on voxel grids",
    "lk_time_surface": "LK on time surfaces",
    "plane_fit": "Plane fitting (normal flow)",
}
SELECTED = json.loads((ROOT / "configs" / "models_frozen.json").read_text())["frontend"]
WINDOW_MS = round(1e3 * SELECTED["window"])
OTHER_WINDOWS_MS = [w for w in (30, 50, 80) if w != WINDOW_MS]
FRONTEND_NAMES = {
    "selected": f"{METHOD_NAMES[SELECTED['method']]} (selected)",
    **{f"fe_{m}": METHOD_NAMES[m] for m in METHOD_NAMES if m not in (SELECTED["method"], "plane_fit")},
    "fe_plane_fit": "Plane fitting (normal flow)",
    **{f"selected_{w}ms": f"{METHOD_NAMES[SELECTED['method']]}, {w} ms" for w in OTHER_WINDOWS_MS},
}

_FUSION = ["M2", "M3", "M4"]
SWEEPS = {
    "B: Event density": dict(
        conditions=["nominal", "density_0.5", "density_0.25", "density_0.1", "density_0.05"],
        x=[100, 50, 25, 10, 5],
        label="Events kept (%)",
        numeric=True,
        reverse=True,
        models=_FUSION,
    ),
    "C: Event noise": dict(
        conditions=["nominal", "noise_1hz", "noise_5hz", "jitter_5ms", "burst"],
        numeric=False,
        models=[*_FUSION, "IAE"],
        x=["nominal", "noise 1 Hz/px", "noise 5 Hz/px", "jitter 5 ms", "intermittent"],
        label="Condition",
    ),
    "E: Visual outages": dict(
        conditions=["nominal", "outage_0.5s", "outage_1s", "outage_2s"],
        x=[0, 0.5, 1, 2],
        numeric=True,
        label="Outage length (s), every 10 s",
        models=_FUSION,
    ),
    "F: Inertial degradation": dict(
        conditions=["nominal", "imu_acc_noise", "imu_gyr_noise", "imu_acc_bias", "imu_gyr_bias", "imu_drop"],
        x=["nominal", "acc. noise", "gyro noise", "acc. bias", "gyro bias", "20 % loss"],
        numeric=False,
        label="Condition",
        models=["M0", *_FUSION],
    ),
    "G: Clock offset": dict(
        conditions=[
            "offset_-50ms",
            "offset_-20ms",
            "offset_-10ms",
            "offset_-5ms",
            "nominal",
            "offset_+5ms",
            "offset_+10ms",
            "offset_+20ms",
            "offset_+50ms",
        ],
        x=[-50, -20, -10, -5, 0, 5, 10, 20, 50],
        numeric=True,
        label="Artificial offset of visual timestamps (ms)",
        models=_FUSION,
    ),
    "H: Windows and update rate": dict(
        conditions=[
            "nominal",
            *(f"window_{w}ms" for w in OTHER_WINDOWS_MS),
            "window_count_15k",
            "window_adaptive_15k",
            "rate_half",
            "rate_quarter",
        ],
        numeric=False,
        label="Condition",
        models=_FUSION,
        x=[f"{WINDOW_MS} ms (nominal)", *(f"{w} ms" for w in OTHER_WINDOWS_MS), "15k events",
           "adaptive 15k", "every 2nd", "every 4th"],
    ),
}


def efficiency_table(f: Frozen) -> pd.DataFrame:
    """Accuracy and cost per processing configuration; marks Pareto-efficient ones for M4."""
    link = {  # timing label -> benchmark condition
        ("selected", 1.0): "nominal",
        ("selected", 0.25): "density_0.25",
        ("selected", 0.05): "density_0.05",
        **{(f"selected_{w}ms", 1.0): f"window_{w}ms" for w in OTHER_WINDOWS_MS},
        **{(k, 1.0): k for k in FRONTEND_NAMES if k.startswith("fe_")},
    }
    err = f.condition_table(list(link.values()), "hexacopter", ["M3", "M4"])
    rows = []
    for (fe, keep), cond in link.items():
        d = f.timing[(f.timing.frontend == fe) & (f.timing.keep == keep) & (f.timing.model == "M4")].iloc[0]
        label = FRONTEND_NAMES[fe].replace(" (selected)", f", {WINDOW_MS} ms") + (
            "" if keep == 1 else f", {100 * keep:.0f} % of events"
        )
        rows.append(
            dict(
                configuration=label,
                latency_ms_per_s=1e3 * d.real_time_factor,
                error_M3=err.loc[cond, "M3"],
                error_M4=err.loc[cond, "M4"],
            )
        )
    t = pd.DataFrame(rows).set_index("configuration")
    t["pareto_M4"] = [
        not ((t.latency_ms_per_s < r.latency_ms_per_s) & (t.error_M4 < r.error_M4)).any() for r in t.itertuples()
    ]
    return t
