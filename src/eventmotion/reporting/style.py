"""Shared visual identity. One colour per model in every figure and dashboard page."""

from __future__ import annotations

import matplotlib as mpl

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
COLORS = {
    "M4": "#257de0",
    "M3": "#f47230",
    "M2": "#00b894",
    "IAE": "#f2a600",
    "M1": "#ee7fac",
    "M0": "#008a17",
    "M5": "#6a4ce2",
}
REFERENCE = "#191919"
MARKERS = {"M4": "o", "M3": "s", "M2": "^", "IAE": "D", "M1": "v", "M0": "P", "M5": "X"}
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def apply() -> None:
    """Install the matplotlib style."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "axes.edgecolor": "#b8b8b8",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 1.8,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 8,
            "svg.hashsalt": "eventmotion",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )
