"""Pinhole camera with radial-tangential or equidistant distortion and per-pixel look-up tables."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Camera:
    """Camera intrinsics.

    ``model`` is ``radtan`` (OpenCV ``k1, k2, p1, p2, k3``) or ``equidistant`` (Kalibr / OpenCV
    fisheye ``k1 .. k4``, used by the MVSEC DAVIS cameras).
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))
    model: str = "radtan"

    def __post_init__(self) -> None:
        self.dist = np.asarray(self.dist, dtype=float).reshape(-1)
        if min(self.fx, self.fy) <= 0 or min(self.width, self.height) <= 0:
            raise ValueError("focal lengths and image size must be positive")
        if self.model not in ("radtan", "equidistant"):
            raise ValueError(f"unknown distortion model {self.model!r}")

    @property
    def K(self) -> np.ndarray:
        """3x3 intrinsic matrix."""
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def _equidistant(self, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Radial scale ``s = theta_d / r`` and ``(ds/dr) / r`` of the equidistant model."""
        k = np.concatenate([self.dist, np.zeros(4)])[:4]
        r = np.maximum(r, 1e-6)
        th = np.arctan(r)
        t2 = th * th
        td = th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))
        dtd = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + 9 * t2 * k[3])))
        ds = (dtd / (1 + r * r) - td / r) / r
        return td / r, np.where(r < 1e-4, 0.0, ds / r)

    def undistort(self, px: np.ndarray) -> np.ndarray:
        """Map pixels ``(N, 2)`` to undistorted normalised coordinates."""
        px = np.asarray(px, dtype=float).reshape(-1, 2)
        xn = (px - [self.cx, self.cy]) / [self.fx, self.fy]
        for _ in range(15):  # Newton iterations on the distortion model
            step = np.linalg.solve(self.distort_jacobian(xn), (px - self.project(xn))[..., None])[..., 0]
            xn = xn + step
            if np.abs(step).max(initial=0.0) < 1e-12:
                break
        return xn

    def project(self, xn: np.ndarray) -> np.ndarray:
        """Map normalised coordinates ``(N, 2)`` to distorted pixels."""
        if self.model == "equidistant":
            s = self._equidistant(np.hypot(xn[:, 0], xn[:, 1]))[0][:, None]
            return xn * s * [self.fx, self.fy] + [self.cx, self.cy]
        k1, k2, p1, p2, k3 = np.concatenate([self.dist, np.zeros(5)])[:5]
        x, y = xn[:, 0], xn[:, 1]
        r2 = x * x + y * y
        rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return np.stack([self.fx * xd + self.cx, self.fy * yd + self.cy], 1)

    def distort_jacobian(self, xn: np.ndarray) -> np.ndarray:
        """Jacobian ``d pixel / d normalised`` with shape ``(N, 2, 2)``."""
        if self.model == "equidistant":
            r = np.hypot(xn[:, 0], xn[:, 1])
            s, ds_r = self._equidistant(r)  # x_d = s(r) x, ds_r = s'(r) / r
            J = s[:, None, None] * np.eye(2) + ds_r[:, None, None] * xn[:, :, None] * xn[:, None, :]
            return J * np.array([self.fx, self.fy])[None, :, None]
        d = np.concatenate([self.dist, np.zeros(max(0, 5 - len(self.dist)))])
        k1, k2, p1, p2, k3 = d[:5]
        x, y = xn[:, 0], xn[:, 1]
        r2 = x * x + y * y
        rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        drad = k1 + r2 * (2 * k2 + 3 * k3 * r2)
        J = np.empty((len(xn), 2, 2))
        J[:, 0, 0] = self.fx * (rad + 2 * x * x * drad + 2 * p1 * y + 6 * p2 * x)
        J[:, 0, 1] = self.fx * (2 * x * y * drad + 2 * p1 * x + 2 * p2 * y)
        J[:, 1, 0] = self.fy * (2 * x * y * drad + 2 * p1 * x + 2 * p2 * y)
        J[:, 1, 1] = self.fy * (rad + 2 * y * y * drad + 6 * p1 * y + 2 * p2 * x)
        return J

    def lookup(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-pixel normalised coordinates ``(H, W, 2)`` and Jacobians ``(H, W, 2, 2)``."""
        if not hasattr(self, "_lut"):
            yy, xx = np.mgrid[0 : self.height, 0 : self.width]
            xn = self.undistort(np.stack([xx.ravel(), yy.ravel()], 1))
            J = self.distort_jacobian(xn)
            self._lut = (
                xn.reshape(self.height, self.width, 2),
                J.reshape(self.height, self.width, 2, 2),
            )
        return self._lut
