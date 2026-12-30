import numpy as np
import pytest

from eventmotion.datasets.synthetic import make_sequence
from eventmotion.evaluation.metrics import flow_metrics, interpolate_gt
from eventmotion.events.preprocessing import Events
from eventmotion.events.representations import voxel_grid
from eventmotion.geometry.planar_motion import flow_matrix, flow_normalised
from eventmotion.optical_flow.frontend import (
    METHODS,
    FrontendConfig,
    VisualMeasurements,
    run_frontend,
    voxel_half_separation,
)
from eventmotion.optical_flow.plane_fitting import fit_planes


def test_plane_fit_on_ideal_moving_edge():
    """A vertical edge moving at 100 px/s produces normal flow (100, 0) px/s."""
    yy, xx = np.mgrid[0:30, 0:40]
    sae = np.stack([xx / 100.0, np.full_like(xx, -1e9, dtype=float)])
    x, y = np.array([10, 20]), np.array([10, 15])
    f = fit_planes(sae, sae[0, y, x], x, y, np.zeros(2, int), 3, 0.2, 0.1, 14, 5, 3000)
    assert np.allclose(f[:, 2:4], [[1, 0], [1, 0]], atol=1e-9)
    assert np.allclose(f[:, 4], 100)


def test_plane_fit_rejects_static_noise(rng):
    sae = rng.uniform(0, 0.1, (2, 40, 40))
    x, y = rng.integers(5, 35, (2, 200))
    f = fit_planes(sae, sae[0, y, x], x, y, np.zeros(200, int), 3, 0.1, 0.10, 14, 5, 3000)
    assert len(f) < 20


def test_voxel_separation_matches_numerical_centroid():
    n = 200_000
    ev = Events(np.linspace(0, 1, n), np.zeros(n, np.int16), np.zeros(n, np.int16), np.ones(n, np.uint8))
    for bins in (4, 5, 7):
        k = bins // 2
        c = []
        for sel in (slice(0, k), slice(bins - k, bins)):
            num = den = 0.0
            for i in range(20):
                part = ev[(ev.t >= i / 20) & (ev.t < (i + 1) / 20)]
                wgt = voxel_grid(part, 1, 1, bins, 0, 1)[sel].sum()
                num, den = num + wgt * (i + 0.5) / 20, den + wgt
            c.append(num / den)
        assert c[1] - c[0] == pytest.approx(voxel_half_separation(bins), abs=5e-3)


@pytest.mark.parametrize("method", METHODS)
def test_frontend_flow_accuracy(seq, method):
    v = run_frontend(seq.events, seq.camera, FrontendConfig(method=method, radius=2), 1.5, 4.5, keep_flow=True)
    assert v.valid.mean() > 0.8
    tc = 0.5 * (v.t0 + v.t1)
    g = interpolate_gt(seq.gt, tc)
    m = np.stack([np.interp(tc, seq.gt.t, seq.meta["plane_m"][:, j]) for j in range(3)], 1)
    P, Q, N = [], [], []
    for k, f in enumerate(v.flow):
        xn = seq.camera.undistort(f[:, :2])
        Q.append(flow_normalised(xn, flow_matrix(g.w_cam[k], g.v_cam[k], m[k])) * seq.camera.fx)
        P.append(f[:, 4] if method == "plane_fit" else f[:, 2:4])
        N.append(f[:, 2:4])
    r = flow_metrics(np.concatenate(P), np.concatenate(Q), np.concatenate(N) if method == "plane_fit" else None)
    assert 0.85 < r["bias_ratio"] < 1.15
    assert r["rel_error"] < 0.25


def test_measurements_roundtrip(tmp_path, vis):
    vis.save(tmp_path / "v.npz")
    w = VisualMeasurements.load(tmp_path / "v.npz")
    assert np.array_equal(w.R, vis.R) and len(w) == len(vis)


def test_frontend_is_deterministic_and_causal(seq):
    cfg = FrontendConfig(radius=2)
    a = run_frontend(seq.events, seq.camera, cfg, 0.02, 2.0)
    past = seq.events[seq.events.t < 2.0]
    b = run_frontend(past, seq.camera, cfg, 0.02, 2.0)
    assert np.array_equal(a.z, b.z)


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        FrontendConfig(method="magic")


def test_flow_metrics_empty_and_exact():
    assert flow_metrics(np.empty((0, 2)), np.empty((0, 2)))["n"] == 0
    f = np.array([[10.0, 0], [0, 20]])
    r = flow_metrics(f, f)
    assert r["epe"] == 0 and r["outliers"] == 0 and r["angular_deg"] == pytest.approx(0, abs=1e-4)


@pytest.mark.parametrize("method", ["lk_count", "lk_time_surface", "lk_voxel"])
def test_measurement_describes_its_stated_interval(method):
    """Rotation measured by flow must match the gyroscope averaged over ``[t0, t1]``, not a shifted interval.

    A constant-velocity scene cannot reveal a wrong time stamp, so the rotation rate changes quickly here.
    """
    seq = make_sequence(
        "rich", 5.0, seed=3, motion="rotation", amplitude=2.0, small=True, noise_rate=0.0, gyr_bias=(0, 0, 0)
    )
    v = run_frontend(seq.events, seq.camera, FrontendConfig(method=method, window=0.05), 0.6, 4.9)
    measured = 0.5 * (v.theta[:, 1] - v.theta[:, 3])  # roll rate in the camera frame
    tc = 0.5 * (v.t0 + v.t1)
    shifts = np.arange(-0.04, 0.041, 0.005)
    err = [np.median(np.abs(measured - np.interp(tc + s, seq.gt.t, seq.gt.w_cam[:, 2]))[v.valid]) for s in shifts]
    assert abs(shifts[int(np.argmin(err))]) < 0.0125
