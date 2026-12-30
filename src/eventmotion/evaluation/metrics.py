"""Trajectory, optical-flow and uncertainty metrics.

Primary quantities are gauge free: camera-frame velocity and relative motion over fixed
intervals do not depend on the arbitrary world frames of estimator and reference.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from eventmotion.datasets.sequence import GroundTruth
from eventmotion.fusion.eskf import Trajectory
from eventmotion.geometry.so3 import rotation_angle


def interpolate_gt(gt: GroundTruth, t: np.ndarray) -> GroundTruth:
    """Reference at times ``t`` (linear for vectors, slerp for rotations)."""
    from scipy.spatial.transform import Rotation, Slerp

    t = np.clip(t, gt.t[0], gt.t[-1])

    def lin(x):
        return np.stack([np.interp(t, gt.t, x[:, j]) for j in range(3)], 1)

    R = Slerp(gt.t, Rotation.from_matrix(gt.R))(t).as_matrix()
    return GroundTruth(t, lin(gt.p), R, lin(gt.v_cam), lin(gt.w_cam))


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares ``dst ~ s R src + t``."""
    ms, md = src.mean(0), dst.mean(0)
    A, B = src - ms, dst - md
    U, D, Vt = np.linalg.svd(B.T @ A / len(src))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    var = (A**2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var) if with_scale and var > 0 else 1.0
    return s, R, md - s * R @ ms


def relative_errors(
    t: np.ndarray, p: np.ndarray, R: np.ndarray, gp: np.ndarray, gR: np.ndarray, delta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Relative pose errors (m, rad) over intervals ``delta`` starting at every sample."""
    j = np.searchsorted(t, t + delta - 1e-6)
    i = np.flatnonzero(j < len(t))
    j = j[i]
    dp = np.einsum("nji,nj->ni", R[i], p[j] - p[i])
    dg = np.einsum("nji,nj->ni", gR[i], gp[j] - gp[i])
    dR = np.einsum("nji,njk->nik", R[i], R[j])
    dgR = np.einsum("nji,njk->nik", gR[i], gR[j])
    return np.linalg.norm(dp - dg, axis=1), rotation_angle(np.einsum("nji,njk->nik", dgR, dR))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def evaluate(
    traj: Trajectory, gt: GroundTruth, R_ci: np.ndarray, camera_frame: bool = False, warmup: float = 2.0,
    fail_velocity: float = 1.0,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Scalar metrics and time series for one run.

    ``camera_frame`` marks M1 output (camera poses, arbitrary scale): its velocity is scaled
    by the least-squares factor before error computation and flagged ``scale_aligned``.
    Metrics exclude the first ``warmup`` seconds for every model.
    """
    ok = (traj.t >= gt.t[0]) & (traj.t <= gt.t[-1])
    t = traj.t[ok]
    g = interpolate_gt(gt, t)
    Rc = traj.R[ok] if camera_frame else traj.R[ok] @ R_ci.T
    v_cam = np.einsum("nji,nj->ni", Rc, traj.v[ok])
    p = traj.p[ok]
    finite = np.isfinite(v_cam).all(1) & np.isfinite(p).all(1)
    sel = finite & (t >= t[0] + warmup)
    out: dict[str, float] = {"scale_aligned": float(camera_frame), "n_windows": float(len(t))}
    series = {"t": t, "v_est": v_cam, "v_gt": g.v_cam, "p_est": p, "p_gt": g.p}
    after = t >= t[0] + warmup
    out["diverged"] = float(not finite[after].all())
    if out["diverged"]:
        # Never average over the surviving part of a diverged run: that would hide the failure.
        return {**out, "failure": 1.0, "vel_rmse": float("inf"), "availability": float("nan")}, series
    s_v = 1.0
    if camera_frame:
        s_v = float((v_cam[sel] * g.v_cam[sel]).sum() / max((v_cam[sel] ** 2).sum(), 1e-12))
        v_cam, p = s_v * v_cam, s_v * p
        series["v_est"] = v_cam
    ev = np.linalg.norm(v_cam - g.v_cam, axis=1)
    series["vel_err"] = ev
    out["vel_rmse"] = _rms(ev[sel])
    out["vel_median"] = float(np.median(ev[t >= t[0] + warmup]))
    out["vel_gt_rms"] = _rms(np.linalg.norm(g.v_cam[sel], axis=1))
    # availability: share of time with error below fail_velocity; failure: never recovering below it
    out["availability"] = float((ev[after] < fail_velocity).mean())
    out["failure"] = float(out["availability"] < 0.5)
    speed = np.linalg.norm(g.v_cam, axis=1)
    mv = sel & (speed > 0.1)
    if mv.any():
        c = (v_cam[mv] * g.v_cam[mv]).sum(1) / (np.linalg.norm(v_cam[mv], axis=1) * speed[mv] + 1e-12)
        out["vel_dir_err_deg"] = float(np.degrees(np.median(np.arccos(np.clip(c, -1, 1)))))
    for d in (1.0, 5.0):
        et, er = relative_errors(t[sel], p[sel], Rc[sel], g.p[sel], g.R[sel], d)
        out[f"rpe_trans_{d:g}s"] = _rms(et)
        out[f"rpe_rot_deg_{d:g}s"] = float(np.degrees(_rms(er)))
    for nm, sc in (("ate_se3", False), ("ate_sim3", True)):
        s, Ra, ta = umeyama(p[sel], g.p[sel], sc)
        out[nm] = _rms(np.linalg.norm(p[sel] @ (s * Ra).T + ta - g.p[sel], axis=1))
    s, Ra, ta = umeyama(p[sel], g.p[sel], camera_frame)
    series["p_aligned"] = p @ (s * Ra).T + ta
    # orientation drift: relative rotation between start and end of the evaluated interval
    i = np.flatnonzero(sel)
    a, b = i[0], i[-1]
    D = (g.R[a].T @ g.R[b]).T @ (Rc[a].T @ Rc[b])
    out["rot_drift_deg_per_min"] = float(np.degrees(rotation_angle(D)) / ((t[b] - t[a]) / 60))
    if "angular_velocity" in traj.meta:
        out["angvel_rmse_deg"] = float(np.degrees(_rms(np.linalg.norm(
            traj.meta["angular_velocity"][ok][sel] - g.w_cam[sel], axis=1))))
    if not camera_frame:
        out.update(consistency(traj, ok, sel, Rc, g, v_cam, series))
    st = traj.status[ok]
    out["accepted"], out["gated"], out["skipped"] = (float((st == k).mean()) for k in (1, 2, 3))
    return out, series


def consistency(traj, ok, sel, Rc, g, v_cam, series) -> dict[str, float]:
    """Velocity NEES (3 dof), empirical ellipsoid coverage and NIS (8 dof)."""
    e = v_cam - g.v_cam
    # covariance of R^T v with the orientation error neglected (gauge: yaw is unobservable)
    P = np.einsum("nji,njk,nkl->nil", Rc, traj.cov_v[ok], Rc)
    P = P + 1e-12 * np.eye(3)
    nees = np.einsum("ni,ni->n", e[sel], np.linalg.solve(P[sel], e[sel][..., None])[..., 0])
    series["vel_std"] = np.sqrt(np.einsum("nii->n", P))
    nis = traj.nis[ok][sel]
    nis = nis[np.isfinite(nis)]
    out = {"nees_v_mean": float(np.mean(nees)), "nees_v_median": float(np.median(nees)),
           "nis_mean": float(np.mean(nis)) if len(nis) else float("nan"),
           "nis_median": float(np.median(nis)) if len(nis) else float("nan")}
    levels = np.array([0.5, 0.8, 0.9, 0.95])
    cov = np.array([(nees <= chi2.ppf(q, 3)).mean() for q in levels])
    out.update({f"coverage_{int(100 * q)}": float(c) for q, c in zip(levels, cov, strict=True)})
    out["calibration_error"] = float(np.abs(cov - levels).mean())
    if sel.sum() > 20 and np.ptp(series["vel_std"][sel]) > 0:
        from scipy.stats import spearmanr

        out["std_error_rank_corr"] = float(spearmanr(series["vel_std"][sel], np.linalg.norm(e[sel], axis=1))[0])
    return out


def recovery_time(t: np.ndarray, err: np.ndarray, outage_end: float, threshold: float, hold: float = 0.2) -> float:
    """Time after ``outage_end`` until the error stays below ``threshold`` for ``hold`` s (inf if never)."""
    i = np.flatnonzero(t >= outage_end)
    good = err[i] < threshold
    n = max(1, int(round(hold / max(np.median(np.diff(t)), 1e-6))))
    run = np.convolve(good, np.ones(n), "valid") if len(good) >= n else np.zeros(0)
    hit = np.flatnonzero(run >= n - 0.5)
    return float(t[i[hit[0]]] - outage_end) if len(hit) else float("inf")


def flow_metrics(pred: np.ndarray, ref: np.ndarray, normal: np.ndarray | None = None) -> dict[str, float]:
    """Flow accuracy. With ``normal`` given, only the component along the edge normal is scored.

    Outliers follow the common convention: error above 3 px *per 100 ms equivalent* is replaced
    here by a relative criterion (error > 30 % of reference speed and > 10 px/s).
    """
    if len(pred) == 0:
        return {"n": 0, "epe": float("nan"), "median_error": float("nan"), "rel_error": float("nan"),
                "bias_ratio": float("nan"), "outliers": float("nan"), "angular_deg": float("nan")}
    if normal is not None:
        r = (ref * normal).sum(1)
        err, mag = np.abs(pred - r), np.abs(r)
        ang = float("nan")
        ratio = float(np.median(pred / np.where(np.abs(r) < 1e-9, np.nan, r))) if mag.max() > 0 else float("nan")
    else:
        err, mag = np.linalg.norm(pred - ref, axis=1), np.linalg.norm(ref, axis=1)
        c = (pred * ref).sum(1) / (np.linalg.norm(pred, axis=1) * mag + 1e-12)
        ang = float(np.degrees(np.median(np.arccos(np.clip(c, -1, 1)))))
        ratio = float(np.median(np.linalg.norm(pred, axis=1) / (mag + 1e-9)))
    return {"n": len(err), "epe": float(err.mean()), "median_error": float(np.median(err)),
            "rel_error": float(np.median(err / (mag + 1e-9))), "bias_ratio": ratio,
            "outliers": float(((err > 0.3 * mag) & (err > 10)).mean()), "angular_deg": ang}
