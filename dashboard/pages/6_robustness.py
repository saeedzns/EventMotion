"""Robustness and ablations."""

import plotly.graph_objects as go
import streamlit as st
from common import COLORS, MODEL_NAMES, frozen, layout, line, table

from eventmotion.reporting.results import SWEEPS

f = frozen()
st.title("Robustness and ablations")
st.caption(
    "Real hexacopter test recordings. Values are velocity RMSE divided by RMS reference speed: 1 means the error is as large as the motion "
    "itself; 10 is the cap, also used for diverged runs. Geometric mean over two recordings and three replicates."
)
name = st.selectbox("Experiment", list(SWEEPS))
sw = SWEEPS[name]
t = f.condition_table(sw["conditions"], "hexacopter", sw["models"]).dropna(axis=1, how="all")
fig = go.Figure()
for m in t.columns:
    if sw["numeric"]:
        line(fig, sw["x"], t[m], m, mode="lines+markers")
    else:
        fig.add_bar(x=sw["x"], y=t[m], name=MODEL_NAMES[m], marker_color=COLORS[m])
fig.add_hline(y=1, line=dict(dash="dash", color="#808080"))
fig.add_annotation(x=1, xref="paper", y=0, yref="y", text="error = motion", showarrow=False, xanchor="right", yanchor="bottom")
fig.update_yaxes(type="log")
if sw.get("reverse"):
    fig.update_xaxes(autorange="reversed")
st.plotly_chart(layout(fig, sw["label"], "Normalised velocity error (log scale)", 420, bargap=0.3), width="stretch")
fail = f.runs[
    (f.runs.stratum == "hexacopter") & f.runs.condition.isin(sw["conditions"]) & f.runs.model.isin(sw["models"])
]
table(t.round(3), "Errors")
table(
    fail.pivot_table(index="condition", columns="model", values="failure").reindex(sw["conditions"]).round(2),
    "Failure rates",
)

st.subheader("Synthetic visual conditions")
st.caption("Synthetic planar scenes, 12 recordings per texture. Never mixed with the real benchmark.")
syn = f.condition_table(
    ["nominal", "texture_shapes", "texture_repetitive", "texture_stripes", "burst", "outage_1s_short"],
    "synthetic",
    ["M2", "M3", "M4"],
)
st.dataframe(syn.round(2), width="stretch")

st.subheader("Ablations of M4")
ab = f.runs[f.runs.model.str.startswith("abl_") | ((f.runs.model == "M4") & f.runs.condition.isin(["nominal", "burst"]))]
ab = (
    ab[ab.stratum == "hexacopter"]
    .pivot_table(index="model", columns=["condition", "sequence"], values="log_error")
    .pipe(lambda d: d.apply("exp"))
)
ab.columns = [f"{c}, {s}" for c, s in ab.columns]
st.dataframe(ab.round(2), width="stretch")
st.caption("abl_beta_0 removes adaptation but keeps M4's noise settings. abl_no_* removes one indicator or the gate.")
