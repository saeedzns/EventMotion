"""Download MVSEC bags from the official server, optionally only the first N seconds.

Long outdoor bags are up to 27 GB. A ROS1 bag stores its chunk index at the end of the file, so
the index plus the chunks of the requested time range can be placed in a sparse local file that
a standard bag reader opens normally.

Usage: python scripts/fetch_mvsec.py SEQUENCE [--seconds 150] [--root data/raw]
"""

from __future__ import annotations

import argparse
import re
import struct
import time
import urllib.request
from pathlib import Path

BASE = "https://visiondata.cis.upenn.edu/mvsec"


def request(url: str, a: int, b: int):
    """Open a byte range with retries."""
    for k in range(8):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"}), timeout=60)
        except OSError as e:
            err = e
            time.sleep(2 + 2 * k)
    raise err


def fields(b: bytes) -> dict[bytes, bytes]:
    """Parse a ROS1 record header."""
    out, o = {}, 0
    while o < len(b):
        n = struct.unpack_from("<I", b, o)[0]
        k, v = b[o + 4 : o + 4 + n].split(b"=", 1)
        out[k] = v
        o += 4 + n
    return out


def fetch_range(url: str, f, a: int, b: int) -> None:
    """Stream bytes ``[a, b]`` into the open file, resuming after interruptions."""
    while a <= b:
        with request(url, a, b) as r:
            f.seek(a)
            try:
                while block := r.read(1 << 20):
                    f.write(block)
                    a += len(block)
            except OSError:
                continue


def fetch(url: str, out: Path, seconds: float | None) -> str:
    """Fetch one bag; returns a short description of what was stored."""
    with request(url, 0, 4095) as r:
        size = int(r.headers["Content-Range"].split("/")[1])
        head = r.read()
    if not head.startswith(b"#ROSBAG V2.0"):
        raise ValueError(f"{url} did not return a ROS bag")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.truncate(size)
        if seconds is None:
            fetch_range(url, f, 0, size - 1)
            return f"{out.name}: complete ({size} bytes)"
        n = struct.unpack_from("<I", head, 13)[0]
        index = struct.unpack("<Q", fields(head[17 : 17 + n])[b"index_pos"])[0]
        fetch_range(url, f, 0, 4095 + 4096)
        fetch_range(url, f, index, size - 1)
        f.flush()
        tail = open(out, "rb")
        tail.seek(index)
        b, o, chunks = tail.read(), 0, []
        tail.close()
        while o < len(b):
            n = struct.unpack_from("<I", b, o)[0]
            h = fields(b[o + 4 : o + 4 + n])
            m = struct.unpack_from("<I", b, o + 4 + n)[0]
            if h[b"op"] == b"\x06":
                t = struct.unpack("<II", h[b"start_time"])
                chunks.append((struct.unpack("<Q", h[b"chunk_pos"])[0], t[0] + t[1] * 1e-9))
            o += 8 + n + m
        chunks.sort()
        t0 = min(c[1] for c in chunks)
        ends = [c[0] for c in chunks[1:]] + [index]
        last = max(e for c, e in zip(chunks, ends, strict=True) if c[1] <= t0 + seconds)
        fetch_range(url, f, 0, last - 1)
        return f"{out.name}: first {seconds:g} s ({last + size - index} of {size} bytes)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--parts", nargs="+", default=["data", "gt"], choices=["data", "gt"])
    a = ap.parse_args()
    scene = re.sub(r"\d+$", "", a.sequence)
    calib = a.root / f"{scene}_calib.zip"
    if not calib.exists():
        calib.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{BASE}/{scene}/{scene}_calib.zip", calib)
    for part in a.parts:
        name = f"{a.sequence}_{part}.bag"
        print(fetch(f"{BASE}/{scene}/{name}", a.root / name, a.seconds), flush=True)


if __name__ == "__main__":
    main()
