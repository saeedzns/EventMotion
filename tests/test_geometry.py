import numpy as np
import pytest

from eventmotion.geometry.camera import Camera
from eventmotion.geometry.planar_motion import (
    design_rows,
    fit_planar_flow,
    flow_matrix,
    flow_normalised,
    matrix_from_theta,
    theta_and_jacobian,
    theta_from_matrix,
)
from eventmotion.geometry.so3 import (
    gravity_aligned_rotation,
    orthonormalise,
    rotation_angle,
    skew,
    so3_exp,
    so3_log,
)


def test_exp_log_roundtrip_and_orthonormality(rng):
    for phi in list(rng.normal(0, 1, (20, 3))) + [np.zeros(3), np.full(3, 1e-9)]:
        R = so3_exp(phi)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1)
        assert np.allclose(so3_log(R), phi, atol=1e-9)


def test_quarter_turn_about_z_moves_x_to_y():
    assert np.allclose(so3_exp(np.array([0, 0, np.pi / 2])) @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_skew_is_cross_product(rng):
    a, b = rng.normal(size=(2, 3))
    assert np.allclose(skew(a) @ b, np.cross(a, b))


def test_orthonormalise_recovers_rotation(rng):
    R = so3_exp(rng.normal(size=3))
    Q = orthonormalise(R + rng.normal(0, 1e-3, (3, 3)))
    assert np.allclose(Q @ Q.T, np.eye(3), atol=1e-12)
    assert rotation_angle(R.T @ Q) < 5e-3


def test_gravity_alignment(rng):
    R = so3_exp(rng.normal(size=3))
    R_wb = gravity_aligned_rotation(R.T @ np.array([0, 0, 9.81]))
    assert np.allclose(R_wb @ R.T @ [0, 0, 9.81], [0, 0, 9.81])
    with pytest.raises(ValueError):
        gravity_aligned_rotation(np.zeros(3))


def test_undistort_inverts_projection_and_jacobian(rng):
    cam = Camera(240, 180, 199.0, 198.8, 132.2, 110.7, np.array([-0.368, 0.151, -3e-4, -3e-4, 0.0]))
    xn = rng.uniform(-0.45, 0.45, (50, 2))
    assert np.allclose(cam.undistort(cam.project(xn)), xn, atol=1e-9)
    J = cam.distort_jacobian(xn)
    h = 1e-6
    for k in range(2):
        d = np.eye(2)[k] * h
        assert np.allclose(J[:, :, k], (cam.project(xn + d) - cam.project(xn - d)) / (2 * h), atol=1e-4)


def test_equidistant_model_matches_opencv_fisheye(rng):
    import cv2

    k = np.array([-0.048, 0.0113, -0.0554, 0.0215])
    cam = Camera(346, 260, 226.4, 226.2, 173.6, 133.7, k, model="equidistant")
    xn = rng.uniform(-0.7, 0.7, (40, 2))
    if hasattr(cv2, "fisheye"):
        ref = cv2.fisheye.distortPoints(xn.reshape(-1, 1, 2), cam.K, k).reshape(-1, 2)
        assert np.allclose(cam.project(xn), ref, atol=1e-6)
    assert np.allclose(cam.undistort(cam.project(xn)), xn, atol=1e-9)
    h = 1e-6
    J = cam.distort_jacobian(xn)
    for j in range(2):
        d = np.eye(2)[j] * h
        assert np.allclose(J[:, :, j], (cam.project(xn + d) - cam.project(xn - d)) / (2 * h), atol=1e-4)


def test_projection_matches_opencv(rng):
    import cv2

    cam = Camera(240, 180, 199.0, 198.8, 132.2, 110.7, np.array([-0.368, 0.151, -3e-4, 2e-4, 0.01]))
    xn = rng.uniform(-0.4, 0.4, (10, 2))
    ref, _ = cv2.projectPoints(np.column_stack([xn, np.ones(10)]), np.zeros(3), np.zeros(3), cam.K, cam.dist)
    assert np.allclose(cam.project(xn), ref.reshape(-1, 2), atol=1e-6)


def test_flow_matrix_matches_finite_difference_of_projection(rng):
    """The analytic planar flow equals the numerical image motion of plane points."""
    w, v, m = rng.normal(size=3), rng.normal(size=3), np.array([0.1, -0.2, 0.8])
    xn = rng.uniform(-0.4, 0.4, (20, 2))
    Xh = np.column_stack([xn, np.ones(20)])
    X = Xh / (Xh @ m)[:, None]
    h = 1e-6
    # camera pose at time h: R = exp(w h), p = v h (in the initial camera frame)
    X1 = (X - v * h) @ so3_exp(w * h)
    num = (X1[:, :2] / X1[:, 2:] - xn) / h
    assert np.allclose(flow_normalised(xn, flow_matrix(w, v, m)), num, atol=1e-4)


def test_theta_gauge_and_jacobians(rng):
    w, v, m = rng.normal(size=(3, 3))
    th, Jw, Jv, Jm = theta_and_jacobian(w, v, m)
    G = flow_matrix(w, v, m)
    assert np.allclose(theta_from_matrix(G + 3.3 * np.eye(3)), th)
    xn = rng.uniform(-0.4, 0.4, (5, 2))
    assert np.allclose(flow_normalised(xn, matrix_from_theta(th)), flow_normalised(xn, G))
    h = 1e-6
    for J, idx in ((Jw, 0), (Jv, 1), (Jm, 2)):
        for k in range(3):
            args = [w.copy(), v.copy(), m.copy()]
            args[idx][k] += h
            assert np.allclose((theta_and_jacobian(*args)[0] - th) / h, J[:, k], atol=1e-5)


def test_robust_fit_recovers_parameters_with_outliers(rng):
    th = theta_from_matrix(flow_matrix(np.array([0.5, -1, 0.3]), np.array([0.3, 0.1, -0.2]), np.array([0, 0.1, 0.8])))
    xn = rng.uniform([-0.6, -0.45], [0.6, 0.45], (600, 2))
    ang = rng.uniform(0, 2 * np.pi, 600)
    A = 200 * design_rows(xn, np.stack([np.cos(ang), np.sin(ang)], 1))
    b = A @ th + rng.normal(0, 2, 600)
    b[:150] += rng.uniform(50, 300, 150)
    fit = fit_planar_flow(A, b)
    assert np.allclose(fit.theta, th, atol=0.05)
    assert fit.inlier_mask[:150].mean() < 0.05 < 0.9 < fit.inlier_mask[150:].mean()
    # compressed system reproduces the inlier normal equations
    Ai, bi = A[fit.inlier_mask], b[fit.inlier_mask]
    assert np.allclose(fit.R.T @ fit.R, Ai.T @ Ai)
    assert np.allclose(fit.R.T @ fit.z, Ai.T @ bi)


def test_fit_refuses_too_few_rows():
    assert fit_planar_flow(np.zeros((5, 8)), np.zeros(5)) is None
