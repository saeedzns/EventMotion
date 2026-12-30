"""Bag reading, conversion, calibration and manifest validation with a hand-built miniature recording."""

import json
import struct

import numpy as np
import pytest

from eventmotion.datasets.mvsec import EVENT_DTYPE, convert, load_calibration, load_sequence, parse_event_array
from eventmotion.datasets.rosbag1 import read_messages
from eventmotion.evaluation.benchmark import SEQUENCES
from eventmotion.utilities.config import ROOT, load_config


def _field(k, v):
    b = k + b"=" + v
    return struct.pack("<I", len(b)) + b


def _record(header, data):
    h = b"".join(_field(k, v) for k, v in header.items())
    return struct.pack("<I", len(h)) + h + struct.pack("<I", len(data)) + data


def _bag(path, messages):
    """Write ``(topic, t, payload)`` messages as one uncompressed chunk."""
    topics = {m[0]: i for i, m in enumerate(messages)}
    body = b"".join(
        _record({b"op": b"\x07", b"conn": struct.pack("<I", i), b"topic": k.encode()}, b"") for k, i in topics.items()
    )
    for k, t, d in messages:
        stamp = struct.pack("<II", int(t), round((t % 1) * 1e9))
        body += _record({b"op": b"\x02", b"conn": struct.pack("<I", topics[k]), b"time": stamp}, d)
    path.write_bytes(
        b"#ROSBAG V2.0\n"
        + _record({b"op": b"\x03"}, b" " * 32)
        + _record({b"op": b"\x05", b"compression": b"none"}, body)
    )


def _head(t):
    return struct.pack("<IIII", 0, int(t), round((t % 1) * 1e9), 0)


def _events(t):
    e = np.zeros(len(t), EVENT_DTYPE)
    e["x"], e["y"], e["p"] = np.arange(len(t)) % 346, np.arange(len(t)) % 260, np.arange(len(t)) % 2
    e["s"], e["ns"] = t.astype(int), np.round((t % 1) * 1e9).astype(int)
    return _head(t[0]) + struct.pack("<II", 260, 346) + struct.pack("<I", len(e)) + e.tobytes()


CALIB = """
cam0:
  T_cam_imu: [[1.0, 0, 0, 0.01], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
  distortion_model: equidistant
  distortion_coeffs: [-0.04, 0.0, 0.0, 0.0]
  intrinsics: [226.0, 226.0, 173.0, 133.0]
  resolution: [346, 260]
"""


@pytest.fixture
def recording(tmp_path):
    t = 100 + np.arange(0, 2, 0.01)
    imu = [
        (
            "/davis/left/imu",
            x,
            _head(x) + np.r_[np.zeros(13), [0.1, 0.2, 0.3], np.zeros(9), [0, 0, 9.8], np.zeros(9)].tobytes(),
        )
        for x in t
    ]
    ev = [("/davis/left/events", x, _events(np.linspace(x, x + 0.009, 50))) for x in t]
    pose = [("/davis/left/pose", x, _head(x) + np.array([0.5 * (x - 100), 0, 0, 0, 0, 0, 1.0]).tobytes()) for x in t]
    img = np.full((4, 5), 2.5, "<f4")
    depth = [
        (
            "/davis/left/depth_image_raw",
            x,
            _head(x)
            + struct.pack("<III", 4, 5, 5)
            + b"32FC1"
            + struct.pack("<BI", 0, 20)
            + struct.pack("<I", 80)
            + img.tobytes(),
        )
        for x in t[::20]
    ]
    _bag(tmp_path / "d.bag", sorted(imu + ev, key=lambda m: m[1]))
    _bag(tmp_path / "g.bag", sorted(pose + depth, key=lambda m: m[1]))
    (tmp_path / "c.yaml").write_text(CALIB)
    return tmp_path


def test_conversion_round_trip(recording):
    info = convert(recording / "d.bag", recording / "g.bag", recording / "out", depth_stride=2)
    assert info["events"] == 200 * 50 and info["imu"] == 200 and info["poses"] == 200 and info["depth"] == 5
    s = load_sequence(recording / "out", recording / "c.yaml", 0.2, 1.8)
    assert np.all(np.diff(s.events.t) >= 0) and 0.2 <= s.events.t[0] and s.events.t[-1] <= 1.8
    np.testing.assert_allclose(s.gyr[0], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(s.acc[0], [0, 0, 9.8])
    np.testing.assert_allclose(s.gt.v_cam[50], [0.5, 0, 0], atol=1e-6)  # constant velocity from poses


def test_time_limit_and_bad_files(recording):
    msgs = list(read_messages(recording / "d.bag", {"/davis/left/imu"}, t_max=0.5))
    assert 49 <= len(msgs) <= 52
    (recording / "x.bag").write_bytes(b"not a bag at all")
    with pytest.raises(ValueError, match="not a ROS1 bag"):
        list(read_messages(recording / "x.bag", {"a"}))
    with pytest.raises(ValueError, match="truncated"):
        parse_event_array(_events(np.linspace(1, 1.1, 50))[:-20])


def test_calibration_loading(recording):
    cam, R, p = load_calibration(recording / "c.yaml")
    assert (cam.width, cam.height, cam.model) == (346, 260, "equidistant")
    np.testing.assert_allclose(R, np.eye(3))
    np.testing.assert_allclose(p, [0.01, 0, 0])
    (recording / "bad.yaml").write_text(CALIB.replace("equidistant", "radtan"))
    with pytest.raises(ValueError, match="distortion"):
        load_calibration(recording / "bad.yaml")


def test_sequence_manifest_is_consistent():
    m = json.loads(SEQUENCES.read_text())["sequences"]
    cfg = load_config(ROOT / "configs" / "sequences.yaml")["sequences"]
    plan = load_config(ROOT / "configs" / "benchmark.yaml")["strata"]
    assert set(m) == set(cfg)
    for k, v in m.items():
        assert v["role"] == cfg[k]["role"]
        assert 0 <= v["t_start"] < v["t_end"] and abs(v["reference_lag"]) < 0.2
        assert all(len(h) == 64 for h in v["sha256"].values())
    used = set(plan["hexacopter"]["sequences"]) | set(plan["car"]["sequences"])
    assert used == {k for k, v in m.items() if v["role"] == "test"}  # development data never enters the evaluation
