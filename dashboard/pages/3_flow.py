"""Optical-flow explorer."""

import numpy as np
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st
from common import excerpts, frozen, layout, pretty, table

from eventmotion.reporting.results import FRONTEND_NAMES

st.title("Optical flow")
d, f = excerpts(), frozen()
st.subheader("Look at individual windows")
st.caption(
    "Development recording indoor flying 1. Reference flow is computed from lidar depth and motion-capture motion."
)
a, b = st.columns(2)
label = a.selectbox("Excerpt", ["slow motion", "typical motion", "fast motion"], index=1)
fe = b.selectbox("Front end", ["count image", "time surface", "voxel grid", "plane fit"])
x = d[f"{label}/{fe}/flow"]
s = x[np.linspace(0, len(x) - 1, min(len(x), 150)).astype(int)]
scale = 0.05
fig = ff.create_quiver(
    s[:, 0], s[:, 1], s[:, 4] * scale, s[:, 5] * scale, scale=1, name="Reference", line=dict(color="#808080", width=1.5)
)
fig.add_traces(
    ff.create_quiver(
        s[:, 0], s[:, 1], s[:, 2] * scale, s[:, 3] * scale, scale=1, name="Estimate", line=dict(color="#257de0", width=2)
    ).data
)
fig.update_yaxes(range=[260, 0], scaleanchor="x")
fig.update_xaxes(range=[0, 346])
c1, c2 = st.columns([3, 2])
c1.plotly_chart(layout(fig, "x (pixel)", "y (pixel)", 420).update_layout(hovermode="closest"), width="stretch")
if fe == "plane fit":
    speed = np.linalg.norm(x[:, 2:4], axis=1)
    n = x[:, 2:4] / np.maximum(speed, 1e-9)[:, None]
    err = np.abs(speed - (x[:, 4:6] * n).sum(1))
    c1.caption(
        "Plane fitting sees only the component across an edge (aperture problem), so arrows need not match the full reference flow. "
        "The error shown is that component's error."
    )
else:
    err = np.linalg.norm(x[:, 2:4] - x[:, 4:6], axis=1)
    c1.caption("Arrows show displacement over 50 ms, whatever the window length.")
c2.metric("Median error in this window", f"{np.median(err):.0f} px/s")
c2.metric("Median reference speed", f"{np.median(np.linalg.norm(x[:, 4:6], axis=1)):.0f} px/s")
h = go.Figure(go.Histogram(x=err, nbinsx=30, marker_color="#257de0"))
c2.plotly_chart(layout(h, "Error (px/s)", "Vectors", 230), width="stretch")

st.subheader("Frozen flow accuracy on the test recordings")
t = f.flow[f.flow.events == "{}"].copy()
t["frontend"] = t.frontend.map(FRONTEND_NAMES)
t["sequence"] = t.sequence.map(pretty)
fig = go.Figure()
for name, g, sym in (
    (n, t[t.sequence == n], m) for n, m in zip(sorted(t.sequence.unique()), ("circle", "square"), strict=False)
):
    fig.add_scatter(
        x=100 * g.rel_error,
        y=g.frontend,
        name=name,
        mode="markers",
        marker=dict(size=12, symbol=sym, color="#257de0" if sym == "circle" else "#f47230"),
    )
st.plotly_chart(
    layout(fig, "Median error relative to reference speed (%)", "", 260).update_layout(hovermode="closest"),
    width="stretch",
)
st.caption(
    "Plane fitting is scored on the normal component only and the other methods on the full vector, so their values are not directly comparable."
)
table(
    t[
        [
            "sequence",
            "frontend",
            "component",
            "epe",
            "median_error",
            "rel_error",
            "angular_deg",
            "outliers",
            "coverage",
            "vectors_per_window",
        ]
    ]
)

st.subheader("Where does flow fail?")
w = f.windows[f.windows.frontend == "selected"]
seq = st.selectbox("Recording", sorted(w.sequence.unique()), format_func=pretty)
g = w[w.sequence == seq]
fig = go.Figure(
    go.Scatter(
        x=g.ref_speed,
        y=g.median_error,
        mode="markers",
        marker=dict(size=6, opacity=0.5, color="#257de0"),
        hovertemplate="reference %{x:.0f} px/s<br>error %{y:.0f} px/s<extra></extra>",
    )
)
st.plotly_chart(
    layout(fig, "Median reference speed in the window (px/s)", "Median error (px/s)", 340).update_layout(
        hovermode="closest"
    ),
    width="stretch",
)
st.caption("Each point is one window of the selected front end.")
