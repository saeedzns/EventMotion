"""MVSEC (Zhu et al., RA-L 2018) bag conversion and loading.

Only the left DAVIS346 (events, on-board IMU) and its reference pose/depth are used.
Reference data feed evaluation only.
"""

from __future__ import annotations

import logging
import struct
from pathlib import Path

import numpy as np
import yaml

from eventmotion.datasets.rosbag1 import read_messages
from eventmotion.datasets.sequence import GroundTruth, Sequence, differentiate_poses
from eventmotion.events.preprocessing import Events, validate_events
from eventmotion.geometry.camera import Camera

log = logging.getLogger(__name__)
EVENT_DTYPE = np.dtype([("x", "<u2"), ("y", "<u2"), ("s", "<u4"), ("ns", "<u4"), ("p", "u1")])


def _header(b: bytes) -> tuple[float, int]:
    """Stamp (s) and byte offset after a ROS1 ``std_msgs/Header``."""
    _, s, ns, n = struct.unpack_from("<IIII", b, 0)
    return s + ns * 1e-9, 16 + n


def parse_event_array(b: bytes) -> np.ndarray:
    """Structured events from a serialised ``dvs_msgs/EventArray``."""
    _, o = _header(b)
    n = struct.unpack_from("<I", b, o + 8)[0]
    if len(b) < o + 12 + n * EVENT_DTYPE.itemsize:
        raise ValueError("truncated event message")
    return np.frombuffer(b, EVENT_DTYPE, n, o + 12)


def parse_imu(b: bytes) -> np.ndarray:
    """``t, gx, gy, gz, ax, ay, az`` from a serialised ``sensor_msgs/Imu``."""
    t, o = _header(b)
    d = np.frombuffer(b, "<f8", 37, o)  # quat 4, cov 9, gyr 3, cov 9, acc 3, cov 9
    return np.concatenate([[t], d[13:16], d[25:28]])


def parse_pose(b: bytes) -> np.ndarray:
    """``t, x, y, z, qx, qy, qz, qw`` from a serialised ``geometry_msgs/PoseStamped``."""
    t, o = _header(b)
    return np.concatenate([[t], np.frombuffer(b, "<f8", 7, o)])


def parse_depth(b: bytes) -> tuple[float, np.ndarray]:
    """Depth image (m) from a serialised 32FC1 ``sensor_msgs/Image``."""
    t, o = _header(b)
    h, w, n = struct.unpack_from("<III", b, o)
    o += 12 + n + 1 + 4  # encoding string, endianness byte, step
    size = struct.unpack_from("<I", b, o)[0]
    if size != 4 * h * w:
        raise ValueError("unexpected depth encoding")
    return t, np.frombuffer(b, "<f4", h * w, o + 4).reshape(h, w)


def convert(
    data_bag: Path, gt_bag: Path, out: Path, depth_stride: int = 4, t_max: float | None = None
) -> dict[str, float]:
    """Convert raw bags to compact ``.npy``/``.npz`` files under ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    ev, imu = [], []
    for topic, _, raw in read_messages(data_bag, {"/davis/left/events", "/davis/left/imu"}, t_max):
        if topic.endswith("events"):
            ev.append(parse_event_array(raw).copy())
        else:
            imu.append(parse_imu(raw))
    e = np.concatenate(ev)
    del ev
    t0 = float(int(e["s"][0]))
    np.save(out / "events_t.npy", (e["s"] - t0) + e["ns"] * 1e-9)
    np.save(out / "events_xyp.npy", np.stack([e["x"], e["y"], e["p"]], 1).astype(np.int16))
    imu = np.array(imu)
    pose, dt, depth = {"pose": [], "odometry": []}, [], []
    k = 0
    for topic, _, raw in read_messages(
        gt_bag, {f"/davis/left/{n}" for n in ("pose", "odometry", "depth_image_raw")}, t_max
    ):
        nm = topic.rsplit("/", 1)[1]
        if nm in pose:
            pose[nm].append(parse_pose(raw))
        else:
            if k % depth_stride == 0:
                t, d = parse_depth(raw)
                dt.append(t)
                depth.append(d.astype(np.float16))
            k += 1
    p = np.array(pose["pose"] or pose["odometry"])
    imu[:, 0] -= t0
    p[:, 0] -= t0
    np.savez(out / "imu_pose.npz", imu=imu, pose=p, t0=t0, pose_source="pose" if pose["pose"] else "odometry")
    np.savez_compressed(out / "depth.npz", t=np.array(dt) - t0, depth=np.array(depth))
    return {"events": len(e), "duration": float(e["s"][-1] - t0), "imu": len(imu), "poses": len(p), "depth": len(dt)}


def load_calibration(path: Path) -> tuple[Camera, np.ndarray, np.ndarray]:
    """Left DAVIS camera, rotation ``R_ci`` (IMU to camera) and translation (m)."""
    c = yaml.safe_load(Path(path).read_text())["cam0"]
    if c["distortion_model"] != "equidistant":
        raise ValueError("unexpected distortion model")
    T = np.array(c["T_cam_imu"], float)
    fx, fy, cx, cy = c["intrinsics"]
    w, h = c["resolution"]
    return Camera(w, h, fx, fy, cx, cy, np.array(c["distortion_coeffs"]), "equidistant"), T[:3, :3], T[:3, 3]


def load_sequence(
    folder: Path, calibration: Path, t_start: float, t_end: float, time_offset: float = 0.0, half_window: float = 0.05,
    margin: float = 0.5,
) -> Sequence:
    """Load ``[t_start, t_end]`` (s relative to the first event second) of a converted sequence.

    IMU and reference samples are kept up to ``margin`` seconds outside the interval.
    """
    from scipy.spatial.transform import Rotation

    folder = Path(folder)
    cam, R_ci, _ = load_calibration(calibration)
    t = np.load(folder / "events_t.npy", mmap_mode="r")
    a, b = np.searchsorted(t, [t_start, t_end])
    q = np.load(folder / "events_xyp.npy", mmap_mode="r")[a:b]
    ev, info = validate_events(Events(np.array(t[a:b]), q[:, 0], q[:, 1], q[:, 2]), cam.width, cam.height)
    log.info("%s: %s", folder.name, info)
    with np.load(folder / "imu_pose.npz") as d:
        imu, pose = d["imu"], d["pose"]
    imu = imu[(imu[:, 0] >= t_start - margin) & (imu[:, 0] <= t_end + margin)]
    _, i = np.unique(pose[:, 0], return_index=True)
    pose = pose[i]
    pose = pose[(pose[:, 0] >= t_start - margin) & (pose[:, 0] <= t_end + margin)]
    R = Rotation.from_quat(pose[:, 4:8]).as_matrix()
    v, w = differentiate_poses(pose[:, 0], pose[:, 1:4], R, half_window)
    gt = GroundTruth(pose[:, 0], pose[:, 1:4], R, v, w)
    return Sequence(folder.name, cam, ev, imu[:, 0], imu[:, 4:7], imu[:, 1:4], gt, R_ci, time_offset, False, info)
