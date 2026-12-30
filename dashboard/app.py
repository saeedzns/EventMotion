"""EventMotion results dashboard. Run with ``streamlit run dashboard/app.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

st.set_page_config(page_title="EventMotion", page_icon=":material/sensors:", layout="wide")

PAGES = [
    ("1_overview", "Overview", "home"),
    ("2_events", "Event explorer", "blur_on"),
    ("3_flow", "Optical flow", "air"),
    ("4_trajectories", "Trajectories", "route"),
    ("5_fusion", "Fusion and uncertainty", "hub"),
    ("6_robustness", "Robustness and ablations", "shield"),
    ("7_efficiency", "Accuracy versus efficiency", "speed"),
    ("8_transparency", "Transparency", "fact_check"),
]
st.navigation(
    [st.Page(f"pages/{f}.py", title=t, icon=f":material/{i}:", default=f.startswith("1_")) for f, t, i in PAGES]
).run()
