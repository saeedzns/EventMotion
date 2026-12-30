"""Accuracy versus efficiency."""

import plotly.graph_objects as go
import streamlit as st
from common import frozen, layout, table

from eventmotion.reporting.results import efficiency_table

f = frozen()
st.title("Accuracy versus efficiency")
env = f.manifest["profiling_environment"]
st.caption(
    f"Single thread, {env['cpu']}. Energy was not measured. Error: geometric mean over the two hexacopter test recordings."
)
t = efficiency_table(f)
fig = go.Figure()
for m, sym, col in (("M4", "circle", "#257de0"), ("M3", "square", "#f47230")):
    fig.add_scatter(
        x=t.latency_ms_per_s,
        y=t[f"error_{m}"],
        mode="markers",
        name="M4 adaptive" if m == "M4" else "M3 gated",
        text=t.index,
        marker=dict(size=13, symbol=sym, color=col),
        hovertemplate="%{text}<br>%{x:.0f} ms per second of data<br>error %{y:.2f}<extra></extra>",
    )
fig.update_yaxes(type="log")
st.plotly_chart(
    layout(fig, "Processing time per second of data (ms)", "Normalised velocity error (log scale)", 440).update_layout(
        hovermode="closest"
    ),
    width="stretch",
)
st.caption("Lower left is better. A configuration is Pareto-efficient when none is both faster and more accurate.")
st.dataframe(t.round(3), width="stretch")

st.subheader("Cost details")
d = f.timing[f.timing.model == "M4"][
    [
        "frontend",
        "keep",
        "window_s",
        "frontend_median_ms",
        "frontend_p95_ms",
        "frontend_p99_ms",
        "events_per_s",
        "real_time_factor",
        "cpu_utilisation",
        "rss_mb",
    ]
]
st.dataframe(d.round(3), width="stretch", hide_index=True)
st.caption("rss_mb includes the loaded recording and is an upper bound for the process, not the algorithm's own need.")

st.subheader("Filter cost and event-triggered updates")
g = f.timing[(f.timing.frontend == "selected") & (f.timing.keep == 1)][
    ["model", "filter_ms", "updates_per_s", "skipped"]
]
st.dataframe(g.round(3), width="stretch", hide_index=True)
st.caption("M5 skips filter updates, not the visual front end, which dominates the cost.")
table(f.timing)
