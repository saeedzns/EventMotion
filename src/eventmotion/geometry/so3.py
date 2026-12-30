"""Rotation utilities on SO(3).

Convention: ``R_ab`` maps coordinates expressed in frame *b* into frame *a*
(``x_a = R_ab @ x_b``). Orientation errors are local (right) perturbations,
``R = R_hat @ exp(dtheta)``. Quaternions are ordered ``(x, y, z, w)``.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix such that ``skew(a) @ b == cross(a, b)``."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


@njit(cache=True)
def so3_exp(phi: np.ndarray) -> np.ndarray:
    """Exponential map from a rotation vector (rad) to a rotation matrix."""
    angle = np.sqrt(phi[0] ** 2 + phi[1] ** 2 + phi[2] ** 2)
    K = skew(phi)
    if angle < 1e-7:
        return np.eye(3) + K + 0.5 * (K @ K)
    a = np.sin(angle) / angle
    b = (1.0 - np.cos(angle)) / angle**2
    return np.eye(3) + a * K + b * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map; accepts a single matrix or a stack ``(N, 3, 3)``."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_rotvec()


def rotation_angle(R: np.ndarray) -> np.ndarray:
    """Geodesic angle (rad) of one matrix or a stack of matrices."""
    return np.linalg.norm(so3_log(R), axis=-1)


@njit(cache=True)
def orthonormalise(R: np.ndarray) -> np.ndarray:
    """Project a nearly orthonormal matrix back onto SO(3)."""
    U, _, Vt = np.linalg.svd(R)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def gravity_aligned_rotation(accel_mean: np.ndarray) -> np.ndarray:
    """Rotation ``R_wb`` with zero yaw whose z-axis opposes gravity.

    ``accel_mean`` is the mean specific force of a (nearly) static sensor, which
    points *up* in the body frame.
    """
    norm = np.linalg.norm(accel_mean)
    if not np.isfinite(norm) or norm < 1.0:
        raise ValueError("specific force too small to define the gravity direction")
    up = accel_mean / norm
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = ref - up * (ref @ up)
    x /= np.linalg.norm(x)
    return np.vstack([x, np.cross(up, x), up])
