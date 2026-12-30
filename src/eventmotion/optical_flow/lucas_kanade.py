"""Pyramidal Lucas-Kanade tracking (OpenCV) on dense event representations."""

from __future__ import annotations

import cv2
import numpy as np


def to_image(rep: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Collapse a representation to a smoothed, contrast-normalised 8-bit image."""
    img = rep.sum(0) if rep.ndim == 3 else rep
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)
    lo, hi = np.percentile(img, [1, 99.5])
    return np.clip((img - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def lk_flow(
    img0: np.ndarray, img1: np.ndarray, dt: float, max_corners: int = 150, fb_tol: float = 0.7
) -> np.ndarray:
    """Sparse flow rows ``(x, y, u, v)`` in px and px/s with a forward-backward check."""
    pts = cv2.goodFeaturesToTrack(img0, max_corners, 0.02, 6)
    if pts is None or dt <= 0:
        return np.empty((0, 4))
    kw = dict(winSize=(15, 15), maxLevel=2)
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(img0, img1, pts, None, **kw)
    p0, s0, _ = cv2.calcOpticalFlowPyrLK(img1, img0, p1, None, **kw)
    pts, p1, p0 = pts.reshape(-1, 2), p1.reshape(-1, 2), p0.reshape(-1, 2)
    ok = (s1.ravel() == 1) & (s0.ravel() == 1) & (np.linalg.norm(p0 - pts, axis=1) < fb_tol)
    # The displacement is assigned to the track midpoint (second-order accurate).
    return np.column_stack([0.5 * (pts + p1), (p1 - pts) / dt])[ok]
