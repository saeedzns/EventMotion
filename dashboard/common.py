"""Shared helpers of the dashboard pages."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from eventmotion.reporting.results import FROZEN, MODEL_NAMES, SEQUENCE_NAMES, Frozen, headline
from eventmotion.reporting.style import COLORS, GRID, INK, MUTED, REFERENCE
from eventmotion.utilities.config import ROOT

__all__ = [
    "COLORS",
    "GRID",
    "INK",
    "MODEL_NAMES",
    "MUTED",
    "REFERENCE",
    "ROOT",
    "SEQUENCE_NAMES",
    "frozen",
    "layout",
    "line",
    "excerpts",
    "numbers",
    "pretty",
    "table",
]
STRATA = {"hexacopter": "Real: hexacopter (primary test)", "car": "Real: car (stress test)", "synthetic": "Synthetic"}


@st.cache_resource
def _load(stamp: float) -> Frozen:
    return Frozen()


def frozen() -> Frozen:
    """Frozen results, or a clear message when they are absent."""
    path = FROZEN / "manifest.json"
    if not path.exists():
        st.error("No frozen results found in results/frozen. See docs/reproducibility.md to create them.")
        st.stop()
    return _load(path.stat().st_mtime)


@st.cache_data
def numbers() -> dict[str, str]:
    """Headline numbers shared with README and report."""
    return headline(Frozen())


@st.cache_data
def excerpts() -> dict[str, np.ndarray]:
    """Small event excerpts of a development recording."""
    path = ROOT / "dashboard" / "assets" / "event_excerpts.npz"
    if not path.exists():
        st.error("Event excerpts are missing. Run scripts/build_demo_assets.py.")
        st.stop()
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def pretty(sequence: str) -> str:
    """Readable sequence name."""
    if sequence in SEQUENCE_NAMES:
        return SEQUENCE_NAMES[sequence]
    return sequence.replace("synthetic_", "synthetic, ").replace("_", " ")


def layout(fig: go.Figure, x: str, y: str, height: int = 380, **kw) -> go.Figure:
    """Consistent, quiet chart styling."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.12, x=0),
        **kw,
    )
    fig.update_xaxes(title=x, showgrid=False, zeroline=False)
    fig.update_yaxes(title=y, gridcolor="rgba(128,128,128,0.25)", zeroline=False)
    return fig


def line(fig: go.Figure, x, y, model: str, **kw) -> None:
    """Add one series in its model's colour (black or white dashes for the reference)."""
    ref = model == "reference"
    fig.add_scatter(
        x=x,
        y=y,
        mode=kw.pop("mode", "lines"),
        name=kw.pop("name", "Reference" if ref else MODEL_NAMES[model]),
        line=dict(width=2, color="#808080" if ref else COLORS[model], dash="dash" if ref else "solid"),
        **kw,
    )


def table(df, label: str = "Data table") -> None:
    """Accessible table view of a chart."""
    with st.expander(label):
        st.dataframe(df, width="stretch")
