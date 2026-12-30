"""Render a Markdown report to PDF with pandoc (HTML) and headless Chromium (print).

Usage: python scripts/build_pdf.py reports/EventMotion_Research_Report.md [--citations]
Needs pandoc and the ``playwright`` Python package with Chromium, or set CHROME to a Chromium binary.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from eventmotion.utilities.config import ROOT

CSS = """
@page { size: A4; margin: 20mm 18mm 18mm 18mm; }
body { font: 10.2pt/1.45 "DejaVu Sans", "Liberation Sans", Arial, sans-serif; color: #191919; max-width: none; margin: 0; }
h1 { font-size: 19pt; line-height: 1.2; margin: 0 0 6pt; }
h2 { font-size: 13.5pt; margin: 18pt 0 5pt; border-bottom: 1px solid #d5d5d5; padding-bottom: 2pt; break-after: avoid; }
h3 { font-size: 11pt; margin: 12pt 0 3pt; break-after: avoid; }
p { margin: 0 0 6pt; } a { color: #1757ac; text-decoration: none; }
table { border-collapse: collapse; width: 100%; font-size: 8.4pt; margin: 6pt 0 9pt; }
tr { break-inside: avoid; } thead { break-after: avoid; }
th { text-align: left; border-bottom: 1.2px solid #191919; padding: 3pt 5pt; vertical-align: bottom; }
td { border-bottom: 1px solid #e4e4e4; padding: 2.6pt 5pt; vertical-align: top; }
figure { margin: 8pt 0 10pt; break-inside: avoid; } img { max-width: 100%; max-height: 225mm; }
figcaption, .note { font-size: 8.4pt; color: #555; margin-top: 3pt; }
code { font: 8.6pt "DejaVu Sans Mono", monospace; background: #f4f4f4; padding: 0 2pt; }
pre { background: #f4f4f4; padding: 6pt; break-inside: avoid; } pre code { background: none; padding: 0; }
.csl-entry { font-size: 8.4pt; margin-bottom: 3pt; padding-left: 14pt; text-indent: -14pt; }
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("--citations", action="store_true", help="resolve [key] citations from docs/references.bib")
    ap.add_argument("--compact", action="store_true", help="smaller type and figures, for one-page documents")
    a = ap.parse_args()
    src = a.source.resolve()
    text = re.sub(r"<!--.*?-->", "", src.read_text(), flags=re.S)
    if a.citations:
        keys = set(re.findall(r"^@\w+\{([^,]+),", (ROOT / "docs" / "references.bib").read_text(), re.M))

        def cite(m):
            parts = re.split(r"[,;] ?", m[1])
            return "[" + "; ".join("@" + p for p in parts) + "]" if all(p in keys for p in parts) else m[0]

        text = re.sub(r"\[([a-z][a-z0-9]*\d{4}[a-z0-9]*(?:[,;] ?[a-z][a-z0-9]*\d{4}[a-z0-9]*)*)\](?!\()", cite, text)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "s.css").write_text(CSS + ("body { font-size: 9.6pt; } h2 { margin-top: 11pt; } figure img { width: 78%; }" if a.compact else ""))
        (t / "in.md").write_text(text)
        cmd = [
            "pandoc",
            str(t / "in.md"),
            "-f",
            "markdown+pipe_tables-yaml_metadata_block",
            "-t",
            "html5",
            "-s",
            "--embed-resources",
            "--mathml",
            "--columns=10000",
            "--metadata",
            f"pagetitle={src.stem.replace('_', ' ')}",
            "--css",
            str(t / "s.css"),
            "--resource-path",
            str(src.parent),
            "-o",
            str(t / "out.html"),
        ]
        if a.citations:
            cmd += ["--citeproc", "--bibliography", str(ROOT / "docs" / "references.bib")]
        subprocess.run(cmd, check=True)
        out = src.with_suffix(".pdf")
        chrome = (
            os.environ.get("CHROME")
            or shutil.which("chromium")
            or shutil.which("google-chrome")
            or "/opt/pw-browsers/chromium"
        )
        subprocess.run(
            [
                chrome,
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={out}",
                f"file://{t / 'out.html'}",
            ],
            check=True,
            capture_output=True,
        )
    print(out, f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
