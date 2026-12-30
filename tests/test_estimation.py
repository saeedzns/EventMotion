from dataclasses import fields, replace

import numpy as np
import pytest

from eventmotion.datasets.synthetic import make_sequence
from eventmotion.evaluation.metrics import evaluate
from eventmotion.fusion.eskf import FusionConfig, _measurement_jacobian, kalman_update, window_mean
from eventmotion.fusion.models import model_config, run_model
from eventmotion.geometry.so3 import so3_exp, so3_log
from eventmotion.imu.propagation import (
    preprocess_imu,
    process_noise,
    propagate_covariance,
    propagate_state,
    transition,
)
from eventmotion.optical_flow.frontend import FrontendConfig, run_frontend
from eventmotion.uncertainty.reliability import covariance_multiplier, qualities

CFG = FusionConfig(sigma_flow=60.0)


def run(seq, vis, name="M2", cfg=CFG, **kw):
    return run_model(name, seq.imu, vis, cfg, seq.R_ci, seq.camera.fx, **kw)


def test_kalman_update_matches_scalar_closed_form():
    P, H = np.array([[4.0]]), np.array([[1.0]])
    dx, Pn, nis = kalman_update(P, H, np.array([2.0]))
    assert dx[0] == pytest.approx(4 / 5 * 2)
    assert Pn[0, 0] == pytest.approx(4 / 5)
    assert nis == pytest.approx(4 / 5)


def test_kalman_update_equals_information_form(rng):
    A = rng.normal(size=(6, 6))
    P, H, r = A @ A.T + np.eye(6), rng.normal(size=(8, 6)), rng.normal(size=8)
    dx, Pn, _ = kalman_update(P, H, r)
    ref = np.linalg.inv(np.linalg.inv(P) + H.T @ H)
    assert np.allclose(Pn, ref) and np.allclose(dx, ref @ H.T @ r)
    assert np.allclose(Pn, Pn.T) and np.linalg.eigvalsh(Pn).min() > 0
    dx, Ph, _ = kalman_update(P, H, r, (2, 4))  # considered states keep their value and variance
    assert np.all(dx[2:4] == 0) and np.allclose(Ph[2:4, 2:4], P[2:4, 2:4]) and np.linalg.eigvalsh(Ph).min() > 0


def _boxplus(x, d):
    p, v, R, ba, bg, m = x
    return p + d[:3], v + d[3:6], R @ so3_exp(d[6:9]), ba + d[9:12], bg + d[12:15], m + d[15:]


def _boxminus(a, b):
    return np.concatenate([a[0] - b[0], a[1] - b[1], so3_log(b[2].T @ a[2]), a[3] - b[3], a[4] - b[4], a[5] - b[5]])


def test_sparse_covariance_propagation_equals_dense(rng):
    A, q = rng.normal(size=(18, 18)), np.abs(rng.normal(size=5))
    P, v = A @ A.T, rng.normal(size=(7, 3))
    F = transition(v[0], so3_exp(v[1]), v[2], v[3], v[4], v[5], v[6], 0.01, so3_exp(v[1]), True, 0.1)
    N = propagate_covariance(P, F, 0.01, q)
    np.testing.assert_allclose(N, F @ P @ F.T + process_noise(0.01, q), rtol=1e-10, atol=1e-10)
    assert np.array_equal(N, N.T)


def test_transition_matrix_matches_finite_differences(rng):
    x = (rng.normal(size=3), rng.normal(size=3), so3_exp(rng.normal(size=3)), *rng.normal(0, 0.1, (2, 3)),
         np.array([0.1, -0.1, 0.9]))
    acc, gyr, dt, R_ci = rng.normal(0, 5, 3), rng.normal(size=3), 1e-4, so3_exp(rng.normal(size=3))

    def f(s):
        p, v, R, m = propagate_state(*s, acc, gyr, dt, R_ci, True)
        return p, v, R, s[3], s[4], m

    F = transition(x[1], x[2], x[3], x[4], x[5], acc, gyr, dt, R_ci)
    x1, h = f(x), 1e-5
    N = np.stack([_boxminus(f(_boxplus(x, h * e)), x1) / h for e in np.eye(18)], 1)
    assert np.allclose((N - np.eye(18)) / dt, (F - np.eye(18)) / dt, atol=5e-2, rtol=1e-2)


def test_measurement_jacobian_matches_finite_differences(rng):
    x = (np.zeros(3), rng.normal(size=3), so3_exp(rng.normal(size=3)), np.zeros(3), rng.normal(0, 0.1, 3),
         np.array([0.1, -0.1, 0.9]))
    w, R_ci, h = rng.normal(size=3), so3_exp(rng.normal(size=3)), 1e-6

    def f(s):
        return _measurement_jacobian(s[1], s[2], s[5], w - s[4], R_ci)

    th, J = f(x)
    N = np.stack([(f(_boxplus(x, h * e))[0] - th) / h for e in np.eye(18)], 1)
    assert np.allclose(N, J, atol=1e-4)


def test_process_noise_positive_semidefinite():
    Q = process_noise(1e-3, np.array([0.02, 0.002, 0.002, 2e-4, 0.3]))
    assert np.allclose(Q, Q.T) and np.linalg.eigvalsh(Q).min() >= -1e-18


def test_window_mean_exact_for_piecewise_constant():
    t = np.array([0.0, 1.0, 2.0, 3.0])
    x = np.array([[1.0] * 3, [3.0] * 3, [5.0] * 3, [7.0] * 3])
    assert np.allclose(window_mean(t, x, np.array([0.5]), np.array([1.5])), 2.0)


def test_imu_preprocessing():
    t = np.array([0.0, 2.0, 1.0, 1.0, np.nan])
    a = np.arange(15.0).reshape(5, 3)
    ts, ac, _ = preprocess_imu(t, a, a)
    assert list(ts) == [0, 1, 2] and len(ac) == 3
    with pytest.raises(ValueError):
        preprocess_imu(t, a[:3], a)


# --- adaptive covariance ---------------------------------------------------------------


def test_multiplier_bounds_and_monotonicity():
    refs = np.array([500, 20, 0.8, 0.9, 100.0])
    on = np.ones(5, bool)
    ref_q = qualities(500, 20, 0.8, 0.9, 100, refs)
    assert np.allclose(ref_q, 1)
    assert covariance_multiplier(ref_q, on, 0.5, 0.1, 100) == pytest.approx(1)
    g = [covariance_multiplier(qualities(500, r, 0.8, 0.9, 100, refs), on, 0.5, 0.1, 100) for r in (5, 20, 80, 1e6)]
    assert np.all(np.diff(g) > 0) and max(g) <= 100
    assert covariance_multiplier(qualities(0, 1e9, 0, 0, 1e9, refs), on, 5, 0.1, 100) == 100
    assert covariance_multiplier(qualities(0, 1e9, 0, 0, 1e9, refs), ~on, 5, 0.1, 100) == 1


def test_zero_strength_reduces_m4_to_m3(seq, vis):
    a, b = run(seq, vis, "M3"), run(seq, vis, "M4", beta=0.0)
    assert np.allclose(a.v, b.v) and np.array_equal(a.status, b.status)


def test_gamma_stays_in_bounds(seq, vis):
    g = run(seq, vis, "M4", beta=2.0, gamma_min=0.2, gamma_max=30.0).gamma
    g = g[np.isfinite(g)]
    assert g.min() >= 0.2 and g.max() <= 30 and np.ptp(g) > 0


def test_config_validation():
    with pytest.raises(ValueError):
        FusionConfig(sigma_flow=-1)
    with pytest.raises(ValueError):
        FusionConfig(indicators=("magic",))
    with pytest.raises(ValueError):
        model_config("M9", CFG)


# --- closed-loop behaviour on synthetic data --------------------------------------------


@pytest.mark.parametrize("name", ["M2", "M3", "M4", "M5", "IAE"])
def test_fusion_tracks_velocity(seq, vis, name):
    tr = run(seq, vis, name)
    out, _ = evaluate(tr, seq.gt, seq.R_ci, warmup=1.5)
    assert out["vel_rmse"] < 0.35 * out["vel_gt_rms"]
    assert out["failure"] == 0
    for C in (tr.cov_v, tr.cov_th):
        assert np.allclose(C, C.transpose(0, 2, 1)) and np.linalg.eigvalsh(C).min() > 0


def test_inertial_only_drifts_and_ignores_vision(seq, vis):
    a = run(seq, vis, "M0")
    broken = replace(vis, z=vis.z * 0 + 1e3)
    assert np.array_equal(a.p, run(seq, broken, "M0").p)
    out, s = evaluate(a, seq.gt, seq.R_ci, warmup=1.5)
    assert s["vel_err"][-1] > s["vel_err"][len(s["t"]) // 3]
    fused, _ = evaluate(run(seq, vis, "M2"), seq.gt, seq.R_ci, warmup=1.5)
    assert out["ate_se3"] > 3 * fused["ate_se3"]


def test_inertial_only_exact_without_noise_or_bias():
    s = make_sequence("shapes", 3.0, seed=2, small=True, acc_noise=0, gyr_noise=0, acc_bias=(0, 0, 0),
                      gyr_bias=(0, 0, 0), noise_rate=0)
    v = run_frontend(s.events, s.camera, FrontendConfig(radius=2), 0.02, 2.9)
    out, _ = evaluate(run(s, v, "M0"), s.gt, s.R_ci, warmup=1.0)
    assert out["vel_rmse"] < 5e-3 and out["rpe_rot_deg_1s"] < 0.05


def test_zero_motion_stays_at_rest():
    s = make_sequence("rich", 3.0, seed=4, motion="static", small=True)
    v = run_frontend(s.events, s.camera, FrontendConfig(radius=2), 0.02, 2.9)
    assert v.valid.mean() < 0.05  # no motion, no events, no fabricated measurement
    tr = run(s, v, "M4")
    assert np.linalg.norm(tr.p[-1]) < 1.0 and np.isfinite(tr.cov_v).all()
    assert np.trace(tr.cov_v[-1]) > np.trace(tr.cov_v[10])  # uncertainty grows without vision


def test_visual_only_pure_rotation():
    s = make_sequence("rich", 4.0, seed=5, motion="rotation", small=True)
    v = run_frontend(s.events, s.camera, FrontendConfig(radius=2), 0.02, 3.9)
    out, _ = evaluate(run(s, v, "M1"), s.gt, s.R_ci, camera_frame=True, warmup=1.5)
    assert out["angvel_rmse_deg"] < 0.35 * np.degrees(np.sqrt((s.gt.w_cam**2).sum(1).mean()))


def test_outage_inflates_uncertainty_then_recovers(seq, vis):
    tc = 0.5 * (vis.t0 + vis.t1)
    out = (tc > 2.5) & (tc < 3.3)
    tr = run(seq, replace(vis, valid=vis.valid & ~out), "M4")
    s = np.sqrt(np.trace(tr.cov_v, axis1=1, axis2=2))
    assert s[np.flatnonzero(out)[-1]] > 1.5 * s[np.flatnonzero(out)[0] - 1]
    assert s[-1] < s[np.flatnonzero(out)[-1]]


def test_gate_rejects_corrupted_window(seq, vis):
    z = vis.z.copy()
    z[120] += 3000
    tr = run(seq, replace(vis, z=z), "M3")
    assert tr.status[120] == 2 and run(seq, replace(vis, z=z), "M2").status[120] == 1


def test_lockout_recovery_after_an_inertial_upset():
    s = make_sequence("rich", duration=8.0, seed=6, small=True)
    v = run_frontend(s.events, s.camera, FrontendConfig(radius=2), 0.02, 7.9)
    s = replace(s, acc=s.acc + np.where((s.imu_t > 1.0) & (s.imu_t < 1.6), 5.0, 0.0)[:, None])  # wrong prediction

    def final_error(max_rejects):
        _, series = evaluate(run(s, v, "M3", max_rejects=max_rejects), s.gt, s.R_ci, warmup=0)
        return np.median(series["vel_err"][-50:])

    assert final_error(10**6) > 2.0  # a plain gate never returns
    assert final_error(10) < 0.3


def test_event_trigger_skips_windows(seq, vis):
    tr = run(seq, vis, "M5", trigger_std=1.0)
    assert (tr.status == 3).mean() > 0.5
    assert np.diff(tr.t[tr.status == 1]).max() < 0.6


def test_rotated_imu_frame_gives_identical_result(seq, vis):
    """Expressing the IMU in another frame must not change camera-frame velocity."""
    from scipy.spatial.transform import Rotation

    Q = Rotation.from_euler("xyz", [90, 0, 90], degrees=True).as_matrix()
    a, _ = evaluate(run(seq, vis), seq.gt, seq.R_ci, warmup=1.5)
    tr = run_model("M2", (seq.imu_t, seq.acc @ Q.T, seq.gyr @ Q.T), vis, CFG, Q.T, seq.camera.fx)
    b, _ = evaluate(tr, seq.gt, Q.T, warmup=1.5)
    assert a["vel_rmse"] == pytest.approx(b["vel_rmse"], rel=1e-3)
    # ... whereas a wrong extrinsic rotation is clearly detectable
    bad, _ = evaluate(run_model("M2", (seq.imu_t, seq.acc @ Q.T, seq.gyr @ Q.T), vis, CFG, np.eye(3), seq.camera.fx),
                      seq.gt, np.eye(3), warmup=1.5)
    assert not bad["vel_rmse"] < 3 * b["vel_rmse"]


def test_timestamp_offset_correction(seq, vis):
    shifted = replace(vis, t0=vis.t0 + 0.03, t1=vis.t1 + 0.03)
    good = run(seq, shifted, time_offset=-0.03)
    assert np.allclose(good.v, run(seq, vis).v, atol=1e-9)


def test_invalid_inputs_raise(seq, vis):
    with pytest.raises(ValueError):
        run(seq, replace(vis, t0=vis.t0 - 5, t1=vis.t1 - 5))


def test_imu_gaps_are_bridged_with_the_recent_mean():
    from eventmotion.imu.propagation import preprocess_imu

    rng = np.random.default_rng(0)
    t = np.arange(0, 1, 0.001)
    acc = np.array([0.0, 0, 9.81]) + rng.normal(0, 10, (1000, 3))
    keep = (t < 0.5) | (t > 0.6)
    ti, a, g = preprocess_imu(t[keep], acc[keep], np.zeros((keep.sum(), 3)))
    i = np.searchsorted(ti, 0.55) - 1  # sample held over the gap
    np.testing.assert_allclose(a[i], acc[449:500].mean(0), atol=0.5)
    assert np.all(np.diff(ti) > 0) and len(ti) == keep.sum() + 1 == len(g)


@pytest.mark.parametrize("model", ["M0", "M1", "M2", "M3", "M4", "M5", "IAE"])
def test_estimates_do_not_depend_on_reference_data(model):
    """Replacing every reference quantity must leave measurements and estimates bit-identical."""
    a = make_sequence("rich", 3.0, seed=5, small=True)
    b = make_sequence("rich", 3.0, seed=5, small=True)
    for f in fields(b.gt):
        x = getattr(b.gt, f.name)
        if isinstance(x, np.ndarray) and x.dtype.kind == "f":
            setattr(b.gt, f.name, np.full_like(x, 1e3))
    fe = FrontendConfig(method="lk_time_surface", window=0.08)
    ta, tb = (run(s, run_frontend(s.events, s.camera, fe, 0.02, 2.9), model) for s in (a, b))
    assert np.array_equal(ta.v, tb.v, equal_nan=True) and np.array_equal(ta.R, tb.R, equal_nan=True)
