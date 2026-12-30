"""Common in-memory sequence container shared by real and synthetic data."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from eventmotion.events.preprocessing import Events
from eventmotion.geometry.camera import Camera


@dataclass
class GroundTruth:
    """Reference camera poses and body-frame twists. Used for evaluation only."""

    t: np.ndarray
    p: np.ndarray
    R: np.ndarray  # camera to reference frame
    v_cam: np.ndarray  # linear velocity in camera coordinates
    w_cam: np.ndarray  # angular velocity in camera coordinates


@dataclass
class Sequence:
    """One recording. ``R_ci`` rotates IMU coordinates into camera coordinates."""

    name: str
    camera: Camera
    events: Events
    imu_t: np.ndarray
    acc: np.ndarray
    gyr: np.ndarray
    gt: GroundTruth
    R_ci: np.ndarray
    time_offset: float = 0.0
    synthetic: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def imu(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(t, acc, gyr)`` tuple."""
        return self.imu_t, self.acc, self.gyr


def differentiate_poses(t: np.ndarray, p: np.ndarray, R: np.ndarray, half_window: float = 0.02) -> tuple:
    """Twist in the moving frame from poses by local quadratic regression (Savitzky-Golay style)."""
    from eventmotion.geometry.so3 import so3_log

    n = len(t)
    dt = float(np.median(np.diff(t)))
    h = max(1, int(round(half_window / dt)))
    i0, i1 = np.clip(np.arange(n) - h, 0, n - 1), np.clip(np.arange(n) + h, 0, n - 1)
    span = (t[i1] - t[i0])[:, None]
    w = so3_log(np.einsum("nji,njk->nik", R[i0], R[i1])) / span
    # express the chord rate in the frame at the centre sample
    w = np.einsum("nji,njk,nk->ni", R, R[i0], w)
    k = np.arange(-h, h + 1)
    num = np.zeros_like(p)
    den = np.zeros(n)
    pad = np.pad(p, ((h, h), (0, 0)), mode="edge")
    tp = np.concatenate([t[0] + k[:h] * dt, t, t[-1] + k[h + 1 :] * dt])
    for j in k:
        s = tp[np.arange(n) + h + j] - t
        num += s[:, None] * (pad[np.arange(n) + h + j] - p)
        den += s * s
    return np.einsum("nji,nj->ni", R, num / den[:, None]), w
