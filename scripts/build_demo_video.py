"""Render the demonstration video from stored data: events, speed estimates and claimed uncertainty of one frozen run.

Needs ffmpeg. The events are an excerpt of a development recording; the curves are frozen results of a test recording. Both are labelled in the video.
Usage: python scripts/build_demo_video.py
"""

from __future__ import annotations

import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eventmotion.reporting import style
from eventmotion.reporting.results import MODEL_NAMES, Frozen, headline
from eventmotion.utilities.config import ROOT

FPS, W, H = 20, 1280, 720
OUT = ROOT / "media" / "eventmotion_demo.mp4"


class Video:
    """Pipe matplotlib figures to ffmpeg."""

    def __init__(self):
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", str(OUT)], stdin=subprocess.PIPE)

    def add(self, fig, n: int = 1) -> None:
        fig.canvas.draw()
        frame = bytes(fig.canvas.buffer_rgba())
        for _ in range(n):
            self.p.stdin.write(frame)


def canvas(dark: bool = False):
    return plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="#10141b" if dark else "white")


def card(v: Video, title: str, lines: list[str], seconds: float) -> None:
    f = canvas(True)
    f.text(0.08, 0.62, title, size=34, weight="bold", color="white")
    for i, t in enumerate(lines):
        f.text(0.08, 0.50 - 0.075 * i, t, size=17, color="#d4dae3")
    v.add(f, int(seconds * FPS))
    plt.close(f)


def main() -> None:
    fz = Frozen()
    n = headline(fz)
    v = Video()
    card(v, "EventMotion", ["Does it help to trust an event camera less when its data look poor?"], 4)

    with np.load(ROOT / "dashboard" / "assets" / "event_excerpts.npz") as d:
        t, xyp = d["fast motion/t"], d["fast motion/xyp"].astype(int)
    f = canvas(True)
    ax = f.add_axes((0.17, 0.05, 0.66, 0.80))
    im = ax.imshow(np.zeros((260, 346, 3), np.uint8), aspect="equal", interpolation="nearest")
    ax.axis("off")
    f.text(0.17, 0.92, "Brightness changes seen by an event camera", size=20, color="white", weight="bold")
    f.text(0.17, 0.875, "Real data, MVSEC indoor flying 1 (development recording, CC BY-SA 4.0), about 20 times slower", size=12, color="#9aa5b4")
    for t0 in np.arange(0, 0.36, 0.0025):
        img = np.full((260, 346, 3), (16, 20, 27), np.uint8)
        s = (t > t0) & (t < t0 + 0.03)
        img[xyp[s, 1], xyp[s, 0]] = np.where(xyp[s, 2:3] > 0, (90, 162, 245), (245, 138, 85))
        im.set_data(img)
        v.add(f)
    plt.close(f)

    seq = "indoor_flying2"
    allm = fz.series("hexacopter", seq)
    s = {m: allm[m] for m in ("M3", "M4")}
    tt = s["M3"]["t"] - s["M3"]["t"][0]
    f = canvas()
    f.text(0.07, 0.93, "Speed estimate during a test flight", size=20, weight="bold")
    f.text(0.07, 0.89, "Frozen result, MVSEC indoor flying 2, nominal condition, 8 times faster", size=12, color=style.MUTED)
    a = f.add_axes((0.07, 0.50, 0.88, 0.34))
    b = f.add_axes((0.07, 0.10, 0.88, 0.30))
    (ref,) = a.plot([], [], "--", color="#1a1a1a", lw=1.5, label="reference")
    est = {m: a.plot([], [], color=style.COLORS[m], lw=2, label=MODEL_NAMES[m])[0] for m in s}
    (err,) = b.plot([], [], color=style.COLORS["M4"], lw=2, label="actual error of M4")
    (std,) = b.plot([], [], ":", color="#1a1a1a", lw=2, label="error claimed by M4 (RMS)")
    speed = {m: np.linalg.norm(x["v_est"], axis=1) for m, x in s.items()}
    r = np.linalg.norm(s["M3"]["v_gt"], axis=1)
    a.set(xlim=(0, tt[-1]), ylim=(0, 2.8), ylabel="Speed (m/s)")
    b.set(xlim=(0, tt[-1]), ylim=(0, 1), ylabel="Velocity error (m/s)", xlabel="Time (s)")
    a.legend(ncols=3, loc="upper left", frameon=False)
    b.legend(ncols=2, loc="upper left", frameon=False)
    for now in np.arange(0, tt[-1], 8 / FPS):
        k = tt <= now
        ref.set_data(tt[k], r[k])
        for m in s:
            est[m].set_data((s[m]["t"] - s[m]["t"][0])[k], speed[m][k])
        err.set_data(tt[k], s["M4"]["vel_err"][k])
        std.set_data(tt[k], s["M4"]["vel_std"][k])
        v.add(f)
    v.add(f, 2 * FPS)
    plt.close(f)
    card(v, "Result: not demonstrated", [f"Error against the fixed-noise filter: {n['h1_change_indoor_flying2']} on one real flight, {n['h1_change_indoor_flying3']} on the other.", "Both intervals include zero.",
         f"On 12 simulated recordings: {n['H1s_change']}.", f"Its 90 % regions held the truth in {n['cov90_M4_hexacopter_nominal']} of cases.", "", "github.com/saeedzns/EventMotion"], 7)
    v.p.stdin.close()
    if v.p.wait():
        raise SystemExit("ffmpeg failed")
    print(OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
