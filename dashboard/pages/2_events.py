"""Event-camera explorer."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import excerpts, layout, table

from eventmotion.events.preprocessing import Events
from eventmotion.events.representations import count_image, time_surface, update_sae, voxel_grid

W, H = 346, 260
st.title("Event-camera explorer")
st.caption(
    "Excerpts of 0.4 s from the MVSEC development recording indoor flying 1 (Zhu et al. 2018, CC BY-SA 4.0). They illustrate "
    "the input data and are not evaluation results."
)
d = excerpts()
labels = sorted({k.split("/")[0] for k in d}, key=["slow motion", "typical motion", "fast motion"].index)
a, b, c = st.columns(3)
label = a.selectbox("Excerpt", labels, index=1)
start = b.slider("Window start (ms)", 0, 350, 100, 10)
length = c.slider("Window length (ms)", 10, 150, 50, 10)
t, xyp = d[f"{label}/t"], d[f"{label}/xyp"]
s = (t >= start / 1e3) & (t < (start + length) / 1e3)
w = Events(t[s].astype(float), xyp[s, 0].astype(int), xyp[s, 1].astype(int), xyp[s, 2].astype(np.uint8))
info = d[f"{label}/info"]
if len(w) == 0:
    st.warning("No events in this window.")
    st.stop()
m = st.columns(4)
m[0].metric("Events in window", f"{len(w):,}")
m[1].metric("Event rate", f"{len(w) / (length / 1e3) / 1e6:.2f} M/s")
m[2].metric("Positive polarity", f"{100 * w.p.mean():.0f} %")
m[3].metric("Reference speed", f"{info[1]:.2f} m/s")

st.subheader("Representations of the same events")
sae = np.full((2, H, W), -1e9)
update_sae(sae, w.t, w.x, w.y, w.p)
images = {
    "Count image": np.minimum(
        count_image(w, W, H).sum(0) if count_image(w, W, H).ndim == 3 else count_image(w, W, H), 6
    ),
    "Time surface": (lambda z: z.max(0) if z.ndim == 3 else z)(time_surface(sae, (start + length) / 1e3)),
    "Voxel grid (central bin)": voxel_grid(w, W, H, 5, start / 1e3, (start + length) / 1e3)[2],
}
notes = {
    "Count image": "Counts events per pixel. Keeps activity, loses timing.",
    "Time surface": "Recency of the last event. Keeps timing, loses counts.",
    "Voxel grid (central bin)": "Signed polarity in one of five time bins. Keeps coarse timing, needs more memory.",
}
for col, (name, img) in zip(st.columns(3), images.items(), strict=True):
    signed = "Voxel" in name
    fig = go.Figure(
        go.Heatmap(
            z=img,
            colorscale=[[0, "#dc3c3d"], [0.5, "#efefef"], [1, "#2370cd"]] if signed else "Blues",
            zmid=0 if signed else None,
            showscale=False,
            hovertemplate="x %{x}, y %{y}<br>value %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(height=290, margin=dict(l=0, r=0, t=0, b=0))
    fig.update_yaxes(autorange="reversed", scaleanchor="x", visible=False)
    fig.update_xaxes(visible=False)
    col.markdown(f"**{name}**")
    col.plotly_chart(fig, width="stretch", key=name)
    col.caption(notes[name])

st.subheader("Event rate over the excerpt")
edges = np.arange(0, 0.4001, 0.01)
fig = go.Figure()
hist = {n: np.histogram(t[xyp[:, 2] == p], edges)[0] / 0.01 / 1e6 for p, n in ((1, "Brighter"), (0, "Darker"))}
for (n, h), col in zip(hist.items(), ("#257de0", "#f47230"), strict=True):
    fig.add_scatter(x=edges[:-1] * 1e3 + 5, y=h, name=n, mode="lines", line=dict(width=2, color=col))
fig.add_vrect(x0=start, x1=start + length, fillcolor="#808080", opacity=0.15, line_width=0)
st.plotly_chart(layout(fig, "Time (ms)", "Rate (million events/s)", 280), width="stretch")
table({"time_ms": edges[:-1] * 1e3 + 5, **hist})
st.info("Few events can mean little motion or little texture, not necessarily a faulty sensor.")
