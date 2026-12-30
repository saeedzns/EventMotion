"""Convert downloaded MVSEC bags to the compact arrays used by the benchmark.

Reads ``ROOT/raw/<seq>_{data,gt}.bag`` and ``ROOT/raw/<scene>_calib.zip``; writes ``ROOT/processed/<seq>/`` and
``ROOT/calib/``, where ROOT is ``EVENTMOTION_DATA`` (default ``data``).
Usage: python scripts/convert_mvsec.py indoor_flying2 [--seconds 100] [--raw DIR]
"""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

from eventmotion.datasets.mvsec import convert
from eventmotion.evaluation.benchmark import data_root


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequence")
    ap.add_argument("--seconds", type=float, help="keep only the first seconds (use the value given to fetch_mvsec.py)")
    ap.add_argument("--raw", type=Path, help="folder with the bags (default ROOT/raw)")
    a = ap.parse_args()
    root = data_root()
    raw = a.raw or root / "raw"
    name = f"camchain-imucam-{re.sub(r'[0-9]+$', '', a.sequence)}.yaml"
    target = root / "calib" / name
    if not target.exists():
        with zipfile.ZipFile(raw / f"{re.sub(r'[0-9]+$', '', a.sequence)}_calib.zip") as z:
            member = next(m for m in z.namelist() if m.endswith(name))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(member))
    bags = (raw / f"{a.sequence}_{part}.bag" for part in ("data", "gt"))
    print(convert(*bags, root / "processed" / a.sequence, 4, a.seconds))


if __name__ == "__main__":
    main()
