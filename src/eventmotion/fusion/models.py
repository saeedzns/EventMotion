"""Model registry: every comparison model differs from its neighbour by one documented switch."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from eventmotion.estimation.visual_only import run_visual_only
from eventmotion.fusion.eskf import FusionConfig, Trajectory, run_fusion
from eventmotion.optical_flow.frontend import VisualMeasurements

MODELS = {
    "M0": "Inertial only",
    "M1": "Event only (scale-free)",
    "M2": "Fixed-noise fusion",
    "M3": "Fixed noise + NIS gate",
    "M4": "Adaptive noise + NIS gate",
    "M5": "Adaptive, event-triggered",
}

_FLAGS = {
    "M0": dict(use_vision=False),
    "M1": {},
    "M2": {},
    "M3": dict(gate=True),
    "M4": dict(gate=True, adaptive=True),
    "M5": dict(gate=True, adaptive=True, event_triggered=True),
    # comparators used in the ablation study
    "M4-nogate": dict(adaptive=True),
    "IAE": dict(gate=True, innovation_adaptive=True),
}


def model_config(name: str, base: FusionConfig, **override) -> FusionConfig:
    """Configuration of model ``name`` derived from shared settings ``base``."""
    if name not in _FLAGS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(_FLAGS)}")
    return replace(base, **{**_FLAGS[name], **override})


def run_model(
    name: str, imu: tuple[np.ndarray, np.ndarray, np.ndarray], vis: VisualMeasurements, base: FusionConfig,
    R_ci: np.ndarray, focal: float, time_offset: float = 0.0, **override,
) -> Trajectory:
    """Run a named model on shared inputs."""
    cfg = model_config(name, base, **override)
    if name == "M1":
        return run_visual_only(vis, cfg, time_offset=time_offset)
    return run_fusion(*imu, vis, cfg, R_ci, focal, time_offset)
