"""Create every figure from frozen results (PNG and SVG). Usage: python experiments/make_figures.py [name ...]"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from eventmotion.events.preprocessing import Events  # noqa: E402
from eventmotion.events.representations import count_image, time_surface, update_sae, voxel_grid  # noqa: E402
from eventmotion.reporting import style  # noqa: E402
from eventmotion.reporting.results import (  # noqa: E402
    FRONTEND_NAMES,
    MODEL_NAMES,
    SWEEPS,
    Frozen,
    efficiency_table,
)
from eventmotion.reporting.results import SEQUENCE_NAMES as SEQ  # noqa: E402
from eventmotion.utilities.config import ROOT  # noqa: E402

OUT = ROOT / "figures"
C, MK = style.COLORS, style.MARKERS
F = Frozen()
YLAB = "Velocity error / RMS speed"


def save(fig, name: str) -> None:
    """Write raster and vector versions."""
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)
    print(name)


def excerpts() -> dict:
    with np.load(ROOT / "dashboard" / "assets" / "event_excerpts.npz") as d:
        return {k: d[k] for k in d.files}


def log_error_axis(ax) -> None:
    """Log axis from good to capped with readable ticks."""
    ax.set_yscale("log")
    ax.set_ylim(0.09, 12)
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.axhline(1, color=style.MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    ax.set(xlim=(0, 110), ylim=(0, 43))
    ax.axis("off")

    def box(x, y, w, h, title, body, color="#f4f4f4", edge="#b8b8b8"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=color, ec=edge, lw=1))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", weight="bold", size=9)
        ax.text(x + w / 2, y + (h - 4) / 2, body, ha="center", va="center", size=7.4, color=style.MUTED, linespacing=1.35)

    def arrow(a, b, text="", dy=1.2):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color="#444444", lw=1.3))
        if text:
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, text, ha="center", size=7.4, color=style.MUTED)

    box(1, 25, 14, 13, "Event camera", "asynchronous\nbrightness changes")
    box(22, 25, 17, 13, "Event flow", "windows, count\nimages, Lucas-\nKanade tracks")
    box(46, 25, 18, 13, "Planar motion fit", "8 parameters,\nrobust fit, compressed\nto 8 rows")
    box(1, 4, 14, 13, "IMU", "angular rate and\nspecific force,\n1 kHz")
    box(22, 4, 17, 13, "Propagation", "velocity, attitude,\nbiases, scene plane")
    box(46, 4, 18, 13, "Quality indicators", "density, residual,\ninliers, coverage,\ntemporal change", "#e8f1fd", C["M4"])
    box(73, 14, 17, 15, "Kalman update", "innovation gate,\nadapted noise $\\gamma\\sigma^2$", "#e8f1fd", C["M4"])
    box(96, 14, 13, 15, "Output", "velocity,\nattitude,\nuncertainty")
    arrow((15, 31.5), (22, 31.5))
    arrow((39, 31.5), (46, 31.5))
    arrow((15, 10.5), (22, 10.5))
    arrow((55, 25), (55, 17))
    arrow((64, 31.5), (73, 25))
    ax.text(69.5, 30.5, "measurement", ha="left", size=7.4, color=style.MUTED)
    arrow((64, 10.5), (73, 18), "$\\gamma$ (M4)", -2.6)
    ax.plot([30.5, 30.5, 81.5], [4, 1.5, 1.5], color="#444444", lw=1.3)
    arrow((81.5, 1.5), (81.5, 14))
    ax.text(68, 2.2, "prediction and covariance", ha="center", size=7.4, color=style.MUTED)
    arrow((90, 21.5), (96, 21.5))
    ax.text(1, 41, "Reference poses and depth are used for scoring only and never enter this diagram.", size=8, color=style.MUTED)
    save(fig, "architecture")


def representations() -> None:
    d = excerpts()
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5))
    for row, label in zip(axes, ("slow motion", "fast motion"), strict=True):
        t, xyp = d[f"{label}/t"], d[f"{label}/xyp"]
        s = (t >= 0.15) & (t < 0.2)
        w = Events(t[s].astype(float), xyp[s, 0].astype(int), xyp[s, 1].astype(int), xyp[s, 2].astype(np.uint8))
        sae = np.full((2, 260, 346), -1e9)
        update_sae(sae, w.t, w.x, w.y, w.p)
        c = count_image(w, 346, 260)
        c = c.sum(0) if c.ndim == 3 else c
        ts = time_surface(sae, 0.2)
        ts = ts.max(0) if ts.ndim == 3 else ts
        vx = voxel_grid(w, 346, 260, 5, 0.15, 0.2)[2]
        row[0].imshow(c, cmap="Blues", vmax=5)
        row[1].imshow(ts, cmap="Blues")
        row[2].imshow(vx, cmap="RdBu", vmin=-2, vmax=2)
        row[0].set_ylabel(f"{label}\n{d[f'{label}/info'][1]:.1f} m/s, {len(w):,} events", color=style.INK)
        for a in row:
            a.set(xticks=[], yticks=[])
            a.grid(False)
            a.spines[["top", "right"]].set_visible(True)
    for a, n in zip(axes[0], ("Count image", "Time surface", "Voxel grid, middle bin"), strict=True):
        a.set_title(n)
    fig.text(0.01, -0.01, "50 ms windows, MVSEC indoor flying 1 (development recording, CC BY-SA 4.0).", size=7.5, color=style.MUTED)
    fig.tight_layout()
    save(fig, "representations")


def flow() -> None:
    d = excerpts()
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for ax, fe in zip(axes, ("count image", "time surface", "voxel grid", "plane fit"), strict=True):
        x = d[f"typical motion/{fe}/flow"]
        x = x[np.linspace(0, len(x) - 1, min(len(x), 70)).astype(int)]
        kw = dict(angles="xy", scale_units="xy", scale=4, width=0.008)
        ax.quiver(x[:, 0], x[:, 1], x[:, 4], x[:, 5], color="#9c9c9c", label="reference", **kw)
        ax.quiver(x[:, 0], x[:, 1], x[:, 2], x[:, 3], color=C["M4"], label="estimate", **kw)
        ax.set(xlim=(0, 346), ylim=(260, 0), xticks=[], yticks=[], aspect="equal")
        ax.set_title({"count image": "LK on count images", "time surface": "LK on time surfaces", "voxel grid": "LK on voxel grids",
                      "plane fit": "Plane fit (normal component)"}[fe])
        ax.grid(False)
        ax.spines[["top", "right"]].set_visible(True)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.02), ncols=2)
    fig.tight_layout()
    save(fig, "optical_flow")


def flow_accuracy() -> None:
    t = F.flow[F.flow.events == "{}"]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    order = list(dict.fromkeys(t.frontend))
    for s, mk, col, dy in zip(sorted(t.sequence.unique()), ("o", "s"), ("#257de0", "#f47230"), (0.12, -0.12), strict=True):
        g = t[t.sequence == s].set_index("frontend").loc[order]
        ax.plot(100 * g.rel_error, np.arange(len(g)) + dy, mk, color=col, ms=8, mec="white", mew=1.2, label=SEQ[s])
    ax.set_yticks(range(len(order)), [FRONTEND_NAMES[o] for o in order], color=style.INK)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0)
    ax.set_xlabel("Median flow error relative to reference speed (%)")
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1))
    save(fig, "flow_accuracy")


def trajectories() -> None:
    seqs = ["indoor_flying2", "indoor_flying3"]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7), gridspec_kw=dict(height_ratios=[1.5, 1]))
    for k, s in enumerate(seqs):
        d = F.series("hexacopter", s)
        ax, bx = axes[0, k], axes[1, k]
        g = d["M3"]
        ax.plot(g["p_gt"][:, 0], g["p_gt"][:, 1], color=style.INK, lw=1.6, ls=(0, (4, 2)), label="reference")
        bx.plot(g["t"] - g["t"][0], np.linalg.norm(g["v_gt"], axis=1), color=style.INK, lw=1.2, ls=(0, (4, 2)), label="reference")
        for m in ("M2", "M3", "M4"):
            if m in d:
                ax.plot(d[m]["p_aligned"][:, 0], d[m]["p_aligned"][:, 1], color=C[m], lw=1.6, label=MODEL_NAMES[m])
                bx.plot(d[m]["t"] - d[m]["t"][0], np.linalg.norm(d[m]["v_est"], axis=1), color=C[m], lw=1.2)
        lim = 1.6 * np.abs(g["p_gt"][:, :2] - g["p_gt"][:, :2].mean(0)).max()
        c = g["p_gt"][:, :2].mean(0)
        ax.set(xlim=(c[0] - lim, c[0] + lim), ylim=(c[1] - lim, c[1] + lim), aspect="equal", xlabel="x (m)", ylabel="y (m)",
               title=f"{SEQ[s]}: position after rigid alignment")
        bx.set(xlabel="Time (s)", ylabel="Speed (m/s)", title="Speed", ylim=(0, 3 * np.linalg.norm(g["v_gt"], axis=1).max()))
    axes[0, 0].legend(loc="upper left")
    fig.text(0.01, -0.01, "One replicate. Axes are limited to the neighbourhood of the reference; curves may leave the view.", size=7.5, color=style.MUTED)
    fig.tight_layout()
    save(fig, "trajectories")


def per_sequence_error() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, gridspec_kw=dict(width_ratios=[2, 4, 4]))
    rng = np.random.default_rng(0)
    for ax, st, title in zip(axes, ("hexacopter", "car", "synthetic"),
                             ("Hexacopter (primary, real)", "Car (stress test, real)", "Synthetic, 12 recordings"), strict=True):
        models = ["M0", "M2", "M3", "M4", "IAE"]
        d = F.runs[(F.runs.stratum == st) & (F.runs.condition == "nominal")]
        groups = sorted(d.sequence.unique()) if st != "synthetic" else models
        for i, g in enumerate(groups):
            for j, m in enumerate(models if st != "synthetic" else [g]):
                e = d[(d.model == m) & ((d.sequence == g) if st != "synthetic" else True)]
                x = i + (0.16 * (j - 2) if st != "synthetic" else 0)
                y = e.norm_error if st != "synthetic" else np.exp(e.groupby("sequence").log_error.mean())
                jit = 0 if st != "synthetic" else rng.uniform(-0.18, 0.18, len(y))
                ax.plot(x + jit * np.ones(len(y)), y, MK[m], color=C[m], ms=5, alpha=0.75, mec="white", mew=0.6)
                ax.plot([x - 0.07, x + 0.07] if st != "synthetic" else [x - 0.25, x + 0.25], [np.exp(np.log(y).mean())] * 2, color=C[m], lw=2.4)
        log_error_axis(ax)
        ax.set_xticks(range(len(groups)), [SEQ.get(g, g) for g in groups])
        ax.set_title(title)
    axes[0].set_ylabel(YLAB)
    h = [plt.Line2D([], [], color=C[m], marker=MK[m], ls="", label=MODEL_NAMES[m]) for m in ("M0", "M2", "M3", "M4", "IAE")]
    fig.legend(handles=h, loc="lower center", ncols=5, bbox_to_anchor=(0.5, -0.08))
    fig.text(0.01, -0.12, "Points: replicates (real) or recordings (synthetic). Bars: geometric mean. 10 is the cap, also used for diverged runs. "
             "Dashed line: error as large as the motion.", size=7.5, color=style.MUTED)
    fig.tight_layout()
    save(fig, "per_sequence_error")


def robustness() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7), sharey=True)
    for ax, (name, sw) in zip(axes.flat, SWEEPS.items(), strict=True):
        t = F.condition_table(sw["conditions"], "hexacopter", sw["models"]).dropna(axis=1, how="all")
        for k, m in enumerate(t.columns):
            x = np.arange(len(t)) + (0 if sw["numeric"] else 0.12 * (k - 1.5))
            ax.plot(x, t[m], marker=MK[m], ms=6, mec="white", mew=0.8, color=C[m], ls="-" if sw["numeric"] else "", lw=1.8)
        log_error_axis(ax)
        ax.set_xticks(range(len(t)), [str(v) for v in sw["x"]], rotation=0 if sw["numeric"] else 25, ha="center" if sw["numeric"] else "right")
        ax.set_xlabel(sw["label"] if sw["numeric"] else "")
        ax.set_title(name)
    for a in axes[:, 0]:
        a.set_ylabel(YLAB)
    h = [plt.Line2D([], [], color=C[m], marker=MK[m], label=MODEL_NAMES[m]) for m in ("M0", "M2", "M3", "M4", "IAE")]
    fig.legend(handles=h, loc="lower center", ncols=5, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    save(fig, "robustness")


def outage() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5), sharey=True)
    for ax, s in zip(axes, ("indoor_flying2", "indoor_flying3"), strict=True):
        d = F.series("hexacopter", s, "outage_2s")
        t0 = d["M3"]["t"][0]
        for m in ("M3", "M4"):
            if m in d:
                ax.plot(d[m]["t"] - t0, d[m]["vel_err"], color=C[m], lw=1.4, label=MODEL_NAMES[m])
        for a in np.arange(8, d["M3"]["t"][-1] - t0 - 4, 10):
            ax.axvspan(a, a + 2, color="#808080", alpha=0.18, lw=0)
        ax.set_yscale("log")
        ax.set_ylim(0.01, 20)
        ax.set(ylabel="Velocity error (m/s)", title=SEQ[s])
    axes[1].set_xlabel("Time (s); grey: no visual measurements")
    axes[0].legend(ncols=2, loc="lower left", bbox_to_anchor=(0.55, 1))
    fig.tight_layout()
    save(fig, "outage_recovery")


def calibration() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), sharey=True)
    lv = [50, 80, 90, 95]
    for ax, st, title in zip(axes, ("hexacopter", "synthetic"), ("Hexacopter (real)", "Synthetic"), strict=True):
        d = F.runs[(F.runs.stratum == st) & (F.runs.condition == "nominal")]
        ax.plot([45, 100], [45, 100], color=style.MUTED, lw=1.2, ls=(0, (5, 3)))
        ax.text(66, 71, "ideal", color=style.MUTED, rotation=36, size=8)
        for m in ("M2", "M3", "M4", "IAE"):
            g = d[d.model == m][[f"coverage_{q}" for q in lv]].mean()
            ax.plot(lv, 100 * g, marker=MK[m], color=C[m], ms=6, mec="white", mew=0.8, label=MODEL_NAMES[m])
        ax.set(xlabel="Claimed coverage (%)", title=title, xlim=(45, 100), ylim=(0, 102))
    axes[0].set_ylabel("Actual coverage of velocity error (%)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    save(fig, "calibration")


def ablation() -> None:
    names = {"M3": "M3 (own settings)", "M4": "M4 (complete)", "abl_beta_0": "no adaptation (β = 0)", "abl_beta_0.125": "β = 0.125",
             "abl_beta_0.25": "β = 0.25", "abl_beta_0.5": "β = 0.5", "abl_beta_1": "β = 1", "abl_no_density": "without density",
             "abl_no_residual": "without residual", "abl_no_inliers": "without inliers", "abl_no_coverage": "without coverage",
             "abl_no_temporal": "without temporal", "abl_no_gate": "without gate", "IAE": "innovation-based instead"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharey=True)
    for ax, cond, title in zip(axes, ("nominal", "burst"), ("Nominal", "Intermittent degradation"), strict=True):
        d = F.runs[(F.runs.stratum == "hexacopter") & (F.runs.condition == cond) & F.runs.model.isin(names)]
        for s, mk, col, dy in zip(("indoor_flying2", "indoor_flying3"), ("o", "s"), ("#257de0", "#f47230"), (-0.15, 0.15), strict=True):
            g = d[d.sequence == s].groupby("model").log_error.agg(["mean", "min", "max"]).reindex(list(names))
            y = np.arange(len(names)) + dy
            ax.hlines(y, np.exp(g["min"]), np.exp(g["max"]), color=col, lw=1.4, alpha=0.6)
            ax.plot(np.exp(g["mean"]), y, mk, color=col, ms=6, mec="white", mew=0.8, label=SEQ[s])
        ax.set_xscale("log")
        ax.set_xlim(0.09, 12)
        ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
        ax.minorticks_off()
        ax.set_title(title)
        ax.set_xlabel(YLAB)
        ax.axvline(1, color=style.MUTED, lw=1.2, ls=(0, (5, 3)))
    axes[0].set_yticks(range(len(names)), list(names.values()), color=style.INK)
    axes[0].set_ylim(len(names) - 0.4, -0.6)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(1, -0.05), ncols=2)
    fig.text(0.01, -0.02, "Marker: geometric mean of three replicates; line: their range.", size=7.5, color=style.MUTED)
    fig.tight_layout()
    save(fig, "ablation")


def pareto() -> None:
    t = efficiency_table(F)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(t.latency_ms_per_s, t.error_M4, "o", color=C["M4"], ms=9, mec="white", mew=1.2, label=MODEL_NAMES["M4"])
    ax.plot(t.latency_ms_per_s, t.error_M3, "s", color=C["M3"], ms=8, mec="white", mew=1.2, label=MODEL_NAMES["M3"])
    for i, r in enumerate(t.itertuples(), 1):
        ax.vlines(r.latency_ms_per_s, min(r.error_M3, r.error_M4), max(r.error_M3, r.error_M4), color="#cfcfcf", lw=1, zorder=0)
        ax.annotate(str(i), (r.latency_ms_per_s, max(r.error_M3, r.error_M4)), xytext=(0, 7), textcoords="offset points", ha="center", size=8)
    log_error_axis(ax)
    ax.set_xlim(0)
    ax.set_xlabel("Processing time per second of data (ms), single thread")
    ax.set_ylabel(YLAB)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2)
    ax.text(1.02, 0.98, "\n".join(f"{i}  {k}" for i, k in enumerate(t.index, 1)), transform=ax.transAxes, va="top", size=7.6, linespacing=1.6)
    save(fig, "pareto")


def failures() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4))
    car = F.series("car", "outdoor_day1")
    ax, t0 = axes[0], car["M3"]["t"][0]
    ax.plot(car["M3"]["t"] - t0, np.linalg.norm(car["M3"]["v_gt"], axis=1), color=style.INK, ls=(0, (4, 2)), lw=1.4, label="reference")
    for m in ("M3", "M4"):
        if m in car:
            ax.plot(car[m]["t"] - t0, np.linalg.norm(car[m]["v_est"], axis=1), color=C[m], lw=1.4, label=MODEL_NAMES[m])
    ax.set(title="Unobservable scale: car, outdoor day 1", xlabel="Time (s)", ylabel="Speed (m/s)",
           ylim=(0, 3 * np.linalg.norm(car["M3"]["v_gt"], axis=1).max()))
    ax.legend(loc="upper left")
    r = F.runs[(F.runs.stratum == "hexacopter") & (F.runs.condition == "nominal")]
    ax = axes[1]
    for m in ("M2", "M3", "M4", "IAE"):
        g = r[r.model == m]
        ax.plot(g.vel_dir_err_deg, g.norm_error, MK[m], color=C[m], ms=7, mec="white", mew=0.8, label=MODEL_NAMES[m])
    ax.set(title="Direction versus size of the error", xlabel="Median direction error (deg)", ylabel=YLAB, xlim=(0, 8))
    log_error_axis(ax)
    ax.legend(loc="lower left")
    ax = axes[2]
    syn = F.condition_table(["nominal", "texture_shapes", "texture_repetitive", "texture_stripes"], "synthetic", ["M2", "M3", "M4"])
    for k, m in enumerate(syn.columns):
        ax.plot(np.arange(4) + 0.15 * (k - 1), syn[m], MK[m], color=C[m], ms=8, mec="white", mew=0.8, label=MODEL_NAMES[m])
    log_error_axis(ax)
    ax.set_xticks(range(4), ["rich", "sparse shapes", "repetitive", "stripes"])
    ax.set(title="Texture (synthetic)", ylabel=YLAB)
    fig.tight_layout()
    save(fig, "failure_cases")


def reliability() -> None:
    h = pd.DataFrame(F.stats["H6"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3), sharey=True)
    inds = ["gamma", "density", "residual", "inliers", "coverage", "temporal"]
    for ax, target, title in zip(axes, ("median_error", "relative_error"), ("Absolute flow error", "Error relative to speed"), strict=True):
        for s, mk, col, dy in zip(("indoor_flying2", "indoor_flying3"), ("o", "s"), ("#257de0", "#f47230"), (-0.13, 0.13), strict=True):
            g = h[(h.target == target) & (h.sequence == s)].set_index("indicator").loc[inds]
            y = np.arange(len(inds)) + dy
            ax.hlines(y, g.ci95.str[0], g.ci95.str[1], color=col, lw=1.6)
            ax.plot(g.spearman, y, mk, color=col, ms=7, mec="white", mew=0.8, label=SEQ[s])
        ax.axvline(0, color=style.MUTED, lw=1)
        ax.set(xlim=(-1, 1), xlabel="Spearman correlation with 95 % interval", title=title)
    axes[0].set_yticks(range(len(inds)), ["combined multiplier γ", "density", "residual", "inlier ratio", "coverage", "temporal change"], color=style.INK)
    axes[0].set_ylim(len(inds) - 0.5, -0.5)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(1, -0.08), ncols=2)
    fig.tight_layout()
    save(fig, "reliability_indicators")


def factorial() -> None:
    """Post-hoc separation of noise settings and adaptation."""
    d = pd.read_csv(ROOT / "results" / "exploratory" / "posthoc_factorial.csv")
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.3), sharey=True)
    cells = [("hexacopter", "nominal"), ("hexacopter", "burst"), ("synthetic", "nominal"), ("synthetic", "burst")]
    for ax, (st, cond) in zip(axes, cells, strict=True):
        for fs, m in (("settings_M3", "M3"), ("settings_M4", "M4")):
            g = d[(d.stratum == st) & (d.condition == cond) & (d.settings == fs)]
            q = np.exp(g.pivot_table(index="sequence", columns="beta", values="log_error"))
            ax.plot([0, 1], q.T, color=C[m], lw=0.8, alpha=0.35)
            ax.plot([0, 1], np.exp(np.log(q).mean()), color=C[m], marker=MK[m], ms=8, lw=2.4, mec="white", mew=1,
                    label=f"noise settings tuned for {m}")
        log_error_axis(ax)
        ax.set(xlim=(-0.25, 1.25), title=f"{'Real' if st == 'hexacopter' else 'Synthetic'}, {'nominal' if cond == 'nominal' else 'intermittent'}")
        ax.set_xticks([0, 1], ["adaptation\noff", "adaptation\non"])
    axes[0].set_ylabel(YLAB)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=2, bbox_to_anchor=(0.5, -0.09))
    fig.text(0.01, -0.13, "Exploratory analysis, designed after the first evaluation. Thin lines: recordings. Thick lines: geometric mean.",
             size=7.5, color=style.MUTED)
    fig.tight_layout()
    save(fig, "posthoc_factorial")


FIGURES = [architecture, representations, flow, flow_accuracy, trajectories, per_sequence_error, robustness, outage, calibration, ablation,
           pareto, failures, reliability, factorial]

if __name__ == "__main__":
    style.apply()
    for fn in FIGURES:
        if len(sys.argv) < 2 or fn.__name__ in sys.argv[1:]:
            fn()
