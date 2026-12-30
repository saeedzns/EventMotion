"""Minimal sequential ROS1 bag (v2.0) reader.

It reads records from the start of the file and never touches the index, so it also works on
partially downloaded bags (see ``scripts/fetch_mvsec.py``).
"""

from __future__ import annotations

import bz2
import struct
from collections.abc import Iterator
from pathlib import Path

MAGIC = b"#ROSBAG V2.0\n"


def parse_header(b: bytes) -> dict[bytes, bytes]:
    """Record header fields (``name=value`` with length prefixes)."""
    out, o = {}, 0
    while o < len(b):
        n = struct.unpack_from("<I", b, o)[0]
        k, v = b[o + 4 : o + 4 + n].split(b"=", 1)
        out[k] = v
        o += 4 + n
    return out


def _records(b: bytes) -> Iterator[tuple[dict[bytes, bytes], int, int]]:
    o = 0
    while o < len(b):
        n = struct.unpack_from("<I", b, o)[0]
        h = parse_header(b[o + 4 : o + 4 + n])
        m = struct.unpack_from("<I", b, o + 4 + n)[0]
        yield h, o + 8 + n, m
        o += 8 + n + m


def _stamp(b: bytes) -> float:
    s, ns = struct.unpack("<II", b)
    return s + ns * 1e-9


def read_messages(path: str | Path, topics: set[str], t_max: float | None = None) -> Iterator[tuple[str, float, bytes]]:
    """Yield ``(topic, record time in s, serialised message)`` in file order.

    Stops at the index, at a hole of a sparse file, or ``t_max`` seconds after the first message.
    """
    names: dict[bytes, str] = {}
    first = None
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path}: not a ROS1 bag")
        while len(raw := f.read(4)) == 4:
            n = struct.unpack("<I", raw)[0]
            if n == 0:  # hole in a sparse file
                return
            h = parse_header(f.read(n))
            size = struct.unpack("<I", f.read(4))[0]
            if h[b"op"] != b"\x05":  # not a chunk
                f.seek(size, 1)
                continue
            data = f.read(size)
            if len(data) < size:
                return
            comp = h[b"compression"]
            if comp == b"bz2":
                data = bz2.decompress(data)
            elif comp != b"none":
                raise ValueError(f"unsupported chunk compression {comp!r}")
            for rh, o, m in _records(data):
                if rh[b"op"] == b"\x07":
                    names[rh[b"conn"]] = rh[b"topic"].decode()
                elif rh[b"op"] == b"\x02":
                    t = _stamp(rh[b"time"])
                    first = t if first is None else first
                    if t_max is not None and t - first > t_max + 1.0:
                        return
                    topic = names[rh[b"conn"]]
                    if topic in topics and (t_max is None or t - first <= t_max):
                        yield topic, t, data[o : o + m]
