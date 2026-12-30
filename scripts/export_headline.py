"""Print frozen headline numbers, figure sizes and the event picture as JSON for the presentation script."""

import json
import re

from build_media import events_png
from PIL import Image

from eventmotion.reporting.results import Frozen, headline
from eventmotion.utilities.config import ROOT

f = Frozen()
n = headline(f)
n.setdefault("runs", f"{f.manifest['runs']:,}")
text = (ROOT / "reports" / "EventMotion_Research_Report.md").read_text()
n["sizes"] = {k: Image.open(ROOT / "figures" / f"{k}.png").size for k in set(re.findall(r"figures/(\w+)\.png", text))}
n["events_png"] = events_png().split(",", 1)[1]
print(json.dumps(n))
