"""Fill numbers marked ``<!--key-->...<!--/-->`` in documents from the frozen results.

Usage: python scripts/update_numbers.py [--check]
"""

from __future__ import annotations

import argparse
import re

from eventmotion.reporting.results import Frozen, headline
from eventmotion.utilities.config import ROOT

DOCS = ["README.md", *(f"reports/{n}.md" for n in ("findings", "EventMotion_Research_Report", "Statistical_Analysis_Report",
                                                   "EventMotion_Executive_Summary"))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail instead of writing when a number differs")
    a = ap.parse_args()
    ref, stale = headline(Frozen()), []
    for d in DOCS:
        p = ROOT / d
        if not p.exists():
            continue
        old = p.read_text()
        new = re.sub(r"<!--([A-Za-z0-9_.]+)-->.*?<!--/-->", lambda m: f"<!--{m[1]}-->{ref[m[1]]}<!--/-->", old)
        if new != old:
            stale.append(d)
            if not a.check:
                p.write_text(new)
    print("updated:" if not a.check else "stale:", stale or "none")
    if a.check and stale:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
