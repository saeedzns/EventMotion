"""Trajectory comparison."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import MODEL_NAMES, STRATA, frozen, layout, line, pretty, table

f = frozen()
st.title("Trajectory comparison")
a, b, c = st.columns(3)
files = sorted(p.stem for p in (f.root / "series").glob("*__nominal__r0.npz"))
stratum = a.selectbox("Data", list(STRATA), format_func=STRATA.get)
seqs = sorted({x.split("__")[1] for x in files if x.startswith(stratum + "__")})
seq = b.selectbox("Recording", seqs, format_func=pretty)
s = f.series(stratum, seq)
models = c.multiselect("Models", list(s), default=[m for m in ("M3", "M4") if m in s], format_func=MODEL_NAMES.get)
if not models:
    st.warning("Select at least one model.")
    st.stop()
st.caption(
    "One replicate, every fourth window. Trajectories are aligned to the reference with a rigid transform (M1 also with scale). "
    "Position is not observable for a velocity-aiding filter, so drift is expected."
)
ref = s[models[0]]
axes = {"x": 0, "y": 1, "z": 2}
plane = st.segmented_control("View", ["x / y", "x / z", "y / z"], default="x / y") or "x / y"
i, j = (axes[k] for k in plane.split(" / "))
fig = go.Figure()
line(fig, ref["p_gt"][:, i], ref["p_gt"][:, j], "reference")
for m in models:
    line(fig, s[m]["p_aligned"][:, i], s[m]["p_aligned"][:, j], m)
fig.update_yaxes(scaleanchor="x")
c1, c2 = st.columns(2)
c1.plotly_chart(
    layout(fig, f"{plane[0]} (m)", f"{plane[-1]} (m)", 460).update_layout(hovermode="closest"), width="stretch"
)
fig = go.Figure()
for m in models:
    t = s[m]["t"] - s[m]["t"][0]
    line(fig, t, np.linalg.norm(s[m]["p_aligned"] - s[m]["p_gt"], axis=1), m)
c2.plotly_chart(layout(fig, "Time (s)", "Position error after alignment (m)", 460), width="stretch")

st.subheader("Speed")
fig = go.Figure()
line(fig, ref["t"] - ref["t"][0], np.linalg.norm(ref["v_gt"], axis=1), "reference")
for m in models:
    line(fig, s[m]["t"] - s[m]["t"][0], np.linalg.norm(s[m]["v_est"], axis=1), m)
st.plotly_chart(layout(fig, "Time (s)", "Speed (m/s)", 320), width="stretch")

name = seq if stratum != "synthetic" else f"synthetic_rich_{seq}"
r = f.runs[
    (f.runs.stratum == stratum)
    & (f.runs.condition == "nominal")
    & (f.runs.sequence == name)
    & ~f.runs.model.str.startswith("abl_")
]
cols = {
    "norm_error": "velocity error / RMS speed",
    "vel_dir_err_deg": "direction error (deg)",
    "rpe_trans_1s": "relative position error, 1 s (m)",
    "rpe_rot_deg_1s": "relative rotation error, 1 s (deg)",
    "ate_se3": "absolute trajectory error (m)",
    "rot_drift_deg_per_min": "rotation drift (deg/min)",
    "failure": "failure rate",
}
st.subheader("Metrics, mean over three replicates")
st.dataframe(r.groupby("model")[list(cols)].mean().rename(columns=cols).round(3), width="stretch")
table(
    {
        "time_s": ref["t"],
        **{f"velocity error {m} (m/s)": s[m]["vel_err"] for m in models if len(s[m]["vel_err"]) == len(ref["t"])},
    }
)
