"""Project overview."""

import re

import pandas as pd
import streamlit as st
from common import ROOT, frozen, numbers, pretty

f, n = frozen(), numbers()
st.title("EventMotion")
st.markdown("**Can uncertainty-aware adaptive visual-inertial sensor fusion improve egomotion estimation under unreliable event-based "
            "visual conditions while maintaining competitive latency and computational efficiency?**")
st.markdown("This dashboard shows frozen results of a comparative study on real event-camera recordings. The adaptive filter (M4) "
            "scales the noise of each visual measurement by five observable quality indicators. The main comparison is with an equally tuned "
            "fixed-noise filter with an innovation gate (M3).")

st.subheader("Primary result")
seqs = [r["sequence"] for r in f.stats["H1"]["sequences"]]
st.markdown(f"Hypothesis H1 (M4 more accurate than M3 on both primary test recordings): **{n['h1_verdict']}**")
for col, s in zip(st.columns(len(seqs)), seqs, strict=True):
    col.metric(f"M4 relative to M3, {pretty(s)}", n[f"h1_change_{s}"], help="Change of velocity RMSE; negative means M4 is more accurate.")
    col.caption(f"95 % interval: {n[f'h1_ci_{s}']}")
e = f.geo_error("hexacopter").loc[["M0", "M2", "M3", "M4", "IAE"]].rename(columns=pretty)
st.markdown("Velocity RMSE divided by RMS reference speed (0 is perfect, 1 is as large as the motion, 10 is the cap)")
e["12 synthetic recordings"] = f.condition_table(["nominal"], "synthetic", list(e.index)).iloc[0]
st.dataframe(e.round(2), width="content")

st.subheader("What else was found")
st.markdown(re.sub(r"<!--.*?-->", "", (ROOT / "reports" / "findings.md").read_text().split("\n", 2)[2]))

st.subheader("System")
st.image(str(ROOT / "figures" / "architecture.png"), width=950)

st.subheader("Scope")
st.dataframe(pd.DataFrame([
    ["Real, hexacopter", "2 test recordings (MVSEC indoor flying 2 and 3)", "primary evaluation"],
    ["Real, car", "4 test recordings (MVSEC outdoor day 1, night 1 to 3; first 100 s)", "declared stress test"],
    ["Synthetic", "12 random planar scenes, plus 3 textures", "controlled tests, reported separately"],
], columns=["Data", "Recordings", "Role"]), width="stretch", hide_index=True)

st.subheader("Important limitations")
st.markdown("""
* Two primary recordings from one building do not support claims about event cameras in general.
* The single-plane scene model is violated indoors, and metric speed is not observable at constant velocity.
* Other datasets could not be downloaded, so there is no cross-dataset test.
* Energy use was not measured, and no neuromorphic hardware was involved.
""")
