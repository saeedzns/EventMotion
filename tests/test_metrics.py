import numpy as np
import pytest

from eventmotion.datasets.sequence import differentiate_poses
from eventmotion.evaluation.metrics import recovery_time, relative_errors, umeyama
from eventmotion.geometry.so3 import so3_exp


def test_umeyama_recovers_similarity(rng):
    X = rng.normal(size=(50, 3))
    R, t = so3_exp(rng.normal(size=3)), rng.normal(size=3)
    s, Re, te = umeyama(X, 2.5 * X @ R.T + t, True)
    assert s == pytest.approx(2.5) and np.allclose(R, Re) and np.allclose(t, te)
    assert umeyama(X, 2.5 * X, False)[0] == 1.0


def test_relative_error_is_gauge_free(rng):
    n = 200
    t = np.arange(n) * 0.01
    p = np.cumsum(rng.normal(0, 0.01, (n, 3)), 0)
    R = np.stack([so3_exp(np.array([0, 0.1, 0.2]) * k * 0.01) for k in range(n)])
    Q, q = so3_exp(rng.normal(size=3)), rng.normal(size=3)
    et, er = relative_errors(t, p @ Q.T + q, Q @ R, p, R, 0.5)
    assert et.max() < 1e-12 and er.max() < 1e-7


def test_differentiate_poses_constant_twist():
    t = np.arange(0, 1, 0.005)
    w, v = np.array([0.2, -0.5, 0.9]), np.array([0.3, 0.1, -0.2])
    R = np.stack([so3_exp(w * s) for s in t])
    vb, wb = differentiate_poses(t, t[:, None] * v, R)
    assert np.allclose(wb[10:-10], w, atol=1e-6)
    assert np.allclose(np.einsum("nij,nj->ni", R, vb)[10:-10], v, atol=1e-9)


def test_recovery_time():
    t = np.arange(0, 5, 0.1)
    e = np.where((t > 1) & (t < 2.95), 1.0, 0.1)
    assert recovery_time(t, e, 2.0, 0.5) == pytest.approx(1.0, abs=0.11)
    assert recovery_time(t, np.ones_like(t), 2.0, 0.5) == np.inf


def test_diverged_runs_are_failures_not_partial_averages(seq, vis):
    from eventmotion.evaluation.metrics import evaluate
    from eventmotion.fusion.eskf import FusionConfig
    from eventmotion.fusion.models import run_model

    tr = run_model("M2", seq.imu, vis, FusionConfig(), seq.R_ci, seq.camera.fx)
    tr.v[-20:] = np.nan
    out, _ = evaluate(tr, seq.gt, seq.R_ci)
    assert out["failure"] == 1 and out["diverged"] == 1 and out["vel_rmse"] == np.inf
