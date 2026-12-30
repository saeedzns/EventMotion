"""Build the social preview and the infographic from frozen results and the event excerpt.

Needs the Playwright Python package or Node module with Chromium only for rendering: the script writes HTML and prints it with the Chromium binary
given by CHROME (default: chromium on PATH). Usage: python scripts/build_media.py
"""

from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from eventmotion.reporting.results import SEQUENCE_NAMES, Frozen, headline
from eventmotion.reporting.style import COLORS
from eventmotion.utilities.config import ROOT

OUT = ROOT / "media"
BLUE, ORANGE = "#5aa2f5", "#f58a55"
BASE = """*{box-sizing:border-box;margin:0}body{font-family:"DejaVu Sans","Liberation Sans",Arial,sans-serif;color:#1a1a1a;background:#fff}"""


def events_png(scale: int = 4) -> str:
    """Real events of a development recording as an image: blue for brighter, orange for darker."""
    with np.load(ROOT / "dashboard" / "assets" / "event_excerpts.npz") as d:
        t, xyp = d["fast motion/t"], d["fast motion/xyp"].astype(int)
    img = np.full((260, 346, 3), (16, 20, 27), np.uint8)
    s = (t > 0.1) & (t < 0.16)
    for x, y, p in xyp[s]:
        img[y, x] = (90, 162, 245) if p > 0 else (245, 138, 85)
    b = io.BytesIO()
    Image.fromarray(img).resize((346 * scale, 260 * scale), Image.NEAREST).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def render(html: str, name: str, w: int, h: int, scale: int = 1) -> None:
    """Screenshot an HTML string with headless Chromium."""
    chrome = os.environ.get("CHROME") or shutil.which("chromium") or shutil.which("google-chrome") or "/opt/pw-browsers/chromium"
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "p.html"
        p.write_text(html)
        subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", f"--window-size={w},{h}",
                        f"--force-device-scale-factor={scale}", f"--screenshot={OUT / name}", f"file://{p}"], check=True, capture_output=True)
    print(name)


def social(img: str) -> str:
    return f"""<html><style>{BASE}
    body{{width:1280px;height:640px;background:#10141b url({img}) right -120px center/1000px no-repeat;color:#fff}}
    .t{{width:700px;height:640px;padding:0 0 0 72px;background:linear-gradient(90deg,#10141b 90%,#10141b00);display:flex;flex-direction:column;justify-content:center;gap:26px}}
    h1{{font-size:76px;letter-spacing:-1px}} p{{font-size:29px;line-height:1.4;color:#d4dae3;max-width:480px}} small{{font-size:19px;color:#9aa5b4}}</style>
    <div class=t><h1>EventMotion</h1><p>Can a filter that judges the quality of its event-camera data estimate motion better?</p>
    <small>Reproducible comparison with frozen results<br>Image: real events, MVSEC (CC BY-SA 4.0)</small></div></html>"""


def bars(f: Frozen) -> str:
    """Horizontal bars, linear scale, capped values marked."""
    groups = [(SEQUENCE_NAMES[s] + " (real)", f.geo_error("hexacopter")[s]) for s in ("indoor_flying2", "indoor_flying3")]
    groups.append(("12 synthetic recordings", f.condition_table(["nominal"], "synthetic", ["M2", "M3", "M4", "IAE"]).iloc[0]))
    top = max(g[m] for _, g in groups for m in ("M3", "M4"))
    out = ""
    for name, g in groups:
        out += f"<div class=g><div class=gn>{name}</div>"
        for m, label in (("M3", "Fixed noise + gate"), ("M4", "Adaptive")):
            out += (f"<div class=r><span>{label}</span><i style='width:{430 * g[m] / top:.0f}px;background:{COLORS[m]}'></i><b>{g[m]:.2f}</b></div>")
        out += "</div>"
    return out


def infographic(f: Frozen, img: str, answer: str, points: list[tuple[str, str]]) -> str:
    n = headline(f)
    cards = "".join(f"<div class=c><h3>{a}</h3><p>{b}</p></div>" for a, b in points)
    steps = "".join(f"<div class=s><em>{i}</em><b>{a}</b><p>{b}</p></div>" for i, (a, b) in enumerate((
        ("See change", "An event camera reports brightness changes, not images."), ("Measure flow", "Tracked patterns show how the image moves."),
        ("Judge quality", "Five indicators rate each measurement."), ("Fuse", "A Kalman filter combines it with an inertial sensor.")), 1))
    return f"""<html><style>{BASE}
    body{{width:1200px;padding:0 0 40px}} header{{background:#10141b url({img}) right -60px center/620px no-repeat;color:#fff;padding:56px 64px;height:330px}}
    header h1{{font-size:54px}} header p{{font-size:25px;line-height:1.4;margin-top:18px;width:540px;color:#dfe5ee}}
    section{{padding:34px 64px 0}} h2{{font-size:27px;margin-bottom:18px}} .steps{{display:grid;grid-template-columns:repeat(4,1fr);gap:22px}}
    .s em{{display:block;width:40px;height:40px;border-radius:20px;background:#1757ac;color:#fff;font-style:normal;font-weight:bold;font-size:20px;text-align:center;line-height:40px;margin-bottom:12px}}
    .s b{{font-size:20px}} .s p{{font-size:17px;line-height:1.4;color:#444;margin-top:6px}}
    .ans{{font-size:23px;line-height:1.45}} .g{{margin-bottom:20px}} .gn{{font-weight:bold;font-size:18px;margin-bottom:6px}}
    .r{{display:flex;align-items:center;gap:12px;font-size:17px;height:32px}} .r span{{width:190px;color:#444}} .r i{{height:22px;border-radius:0 4px 4px 0}}
    .row{{display:grid;grid-template-columns:720px 1fr;gap:30px}} .note{{font-size:16px;color:#555;line-height:1.45}}
    .cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}} .c{{background:#f2f5f9;border-radius:12px;padding:20px 22px}} .c h3{{font-size:20px}} .c p{{font-size:17px;line-height:1.45;color:#333;margin-top:8px}}
    footer{{padding:30px 64px 0;font-size:15px;line-height:1.5;color:#555}}</style>
    <header><h1>EventMotion</h1><p>Does a motion estimator improve when it trusts each camera measurement according to its quality?</p></header>
    <section><h2>How it works</h2><div class=steps>{steps}</div></section>
    <section><h2>What we found</h2><p class=ans>{answer}</p></section>
    <section class=row><div>{bars(f)}</div><div class=note><b>How to read this</b><br>Velocity error divided by typical speed. Shorter is better; 1 means an error as large as the motion.<br><br>
    Primary hypothesis: <b>{n['h1_verdict']}</b>.</div></section>
    <section><div class=cards>{cards}</div></section>
    <footer>Two real test flights and 12 simulated recordings. One real dataset (MVSEC, CC BY-SA 4.0). Results have not been independently reviewed. Energy was not measured.<br>
    github.com/saeedzns/EventMotion</footer></html>"""


def main() -> None:
    OUT.mkdir(exist_ok=True)
    img, f = events_png(), Frozen()
    render(social(img), "social_preview.png", 1280, 640)
    text = (ROOT / "media" / "infographic_text.md").read_text().strip().split("\n\n")
    n = headline(f)
    text = [t.format(**n) for t in text]
    points = [tuple(t.split("\n", 1)) for t in text[1:]]
    render(infographic(f, img, text[0], points), "infographic.png", 1200, 1410, 2)


if __name__ == "__main__":
    main()
