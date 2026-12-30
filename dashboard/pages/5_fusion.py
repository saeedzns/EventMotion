"""Sensor fusion and uncertainty."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import MODEL_NAMES, STRATA, frozen, layout, line, pretty, table

f = frozen()
st.title("Sensor fusion and uncertainty")
a, b, c = st.columns(3)
stratum = a.selectbox("Data", ["hexacopter", "synthetic"], format_func=STRATA.get)
conds = {"nominal": "Nominal", "burst": "Intermittent degradation", "outage_2s": "2 s visual outages"}
have = [k for k in conds if list((f.root / "series").glob(f"{stratum}__*__{k}__r0.npz"))]
cond = b.selectbox("Condition", have, format_func=conds.get)
seq = c.selectbox(
    "Recording",
    sorted(p.stem.split("__")[1] for p in (f.root / "series").glob(f"{stratum}__*__{cond}__r0.npz")),
    format_func=pretty,
)
s = f.series(stratum, seq, cond)
models = [m for m in ("M3", "M4", "IAE") if m in s]

st.subheader("How strongly is vision trusted?")
fig = go.Figure()
for m in ("M4", "IAE"):
    if m in s:
        line(fig, s[m]["t"] - s[m]["t"][0], s[m]["gamma"], m)
fig.update_yaxes(type="log")
st.plotly_chart(layout(fig, "Time (s)", "Variance multiplier (log scale)", 300), width="stretch")
st.caption("1 is the variance at development-typical quality. Higher values reduce the weight of vision.")

st.subheader("Claimed uncertainty and actual error")
m = (
    st.segmented_control(
        "Model", models, default=models[-1] if "M4" not in models else "M4", format_func=MODEL_NAMES.get
    )
    or models[0]
)
fig = go.Figure()
t = s[m]["t"] - s[m]["t"][0]
fig.add_scatter(
    x=t, y=s[m]["vel_std"], name="Claimed (RMS)", mode="lines", line=dict(width=2, color="#808080", dash="dash")
)
line(fig, t, s[m]["vel_err"], m, name="Actual error")
st.plotly_chart(layout(fig, "Time (s)", "Velocity (m/s)", 320), width="stretch")

st.subheader("Calibration")
r = f.runs[(f.runs.stratum == stratum) & (f.runs.condition == cond) & f.runs.model.isin(["M2", "M3", "M4", "IAE"])]
cov = r.groupby("model")[["coverage_50", "coverage_80", "coverage_90", "coverage_95"]].mean()
fig = go.Figure()
line(fig, [50, 95], [50, 95], "reference", name="Ideal")
for k in cov.index:
    line(fig, [50, 80, 90, 95], 100 * cov.loc[k], k, mode="lines+markers")
c1, c2 = st.columns(2)
c1.plotly_chart(layout(fig, "Claimed coverage (%)", "Actual coverage (%)", 380), width="stretch")
c1.caption(
    "Below the dashed line means over-confident. Diverged runs have no coverage value and are left out here only."
)
nis = s[m]["nis"][np.isfinite(s[m]["nis"])]
fig = go.Figure(go.Histogram(x=np.log10(np.maximum(nis, 1e-2)), nbinsx=40, marker_color="#257de0"))
fig.add_vline(x=np.log10(20.09), line=dict(dash="dash", color="#808080"), annotation_text="gate 20.1")
c2.plotly_chart(layout(fig, "log10 of the innovation statistic (NIS)", "Windows", 380), width="stretch")
c2.caption(f"{MODEL_NAMES[m]}. A consistent filter has mean 8, i.e. 0.9 on this axis.")
table(cov.round(3))

st.subheader("Do the indicators predict flow error?")
h6 = pd.DataFrame(f.stats["H6"])
h6 = h6[h6.target == "median_error"].assign(
    low=lambda d: d.ci95.str[0], high=lambda d: d.ci95.str[1], sequence=lambda d: d.sequence.map(pretty)
)
st.dataframe(h6[["sequence", "indicator", "spearman", "low", "high", "n"]].round(2), width="stretch", hide_index=True)
st.caption(
    "Spearman correlation with the median flow error per window; 95 % block-bootstrap interval. Gamma is the combined multiplier."
)

st.subheader("Recovery after visual outages")
o = f.runs[f.runs.condition.str.startswith("outage") & (f.runs.stratum == "hexacopter")]
o = (
    o.groupby(["condition", "model"])[["recovery_time_mean", "outage_peak_error"]]
    .mean()
    .rename(columns={"recovery_time_mean": "recovery time (s), at most 10", "outage_peak_error": "peak error (m/s)"})
)
st.dataframe(o.round(2), width="stretch")
