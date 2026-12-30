# ruff: noqa: E501
"""Build docs/references.bib from Crossref metadata so bibliographic fields are not hand-typed.

Run: python scripts/build_bibliography.py   (needs network access to api.crossref.org)
"""

from __future__ import annotations

import concurrent.futures as cf
import html
import json
import time
import urllib.request
from pathlib import Path

DOIS = {
    "gallego2022survey": "10.1109/TPAMI.2020.3008413",
    "lichtsteiner2008dvs": "10.1109/JSSC.2007.914337",
    "brandli2014davis": "10.1109/JSSC.2014.2342715",
    "mueggler2017dataset": "10.1177/0278364917691115",
    "zhu2018mvsec": "10.1109/LRA.2018.2800793",
    "gehrig2021dsec": "10.1109/LRA.2021.3068942",
    "klenk2021tumvie": "10.1109/IROS51168.2021.9636728",
    "gao2022vector": "10.1109/LRA.2022.3186770",
    "chaney2023m3ed": "10.1109/CVPRW59228.2023.00419",
    "benosman2014flow": "10.1109/TNNLS.2013.2273537",
    "rueckauer2016flow": "10.3389/fnins.2016.00176",
    "lagorce2017hots": "10.1109/TPAMI.2016.2574707",
    "gallego2017angular": "10.1109/LRA.2016.2647639",
    "gallego2018cmax": "10.1109/CVPR.2018.00407",
    "zhu2018evflownet": "10.15607/RSS.2018.XIV.062",
    "zhu2019unsupervised": "10.1109/CVPR.2019.00108",
    "gehrig2021eraft": "10.1109/3DV53792.2021.00030",
    "shiba2022secrets": "10.1007/978-3-031-19797-0_36",
    "zhu2017evio": "10.1109/CVPR.2017.616",
    "rebecq2017evio": "10.5244/C.31.16",
    "rebecq2017evo": "10.1109/LRA.2016.2645143",
    "vidal2018ultimate": "10.1109/LRA.2018.2793357",
    "mueggler2018continuous": "10.1109/TRO.2018.2858287",
    "zhou2021esvo": "10.1109/TRO.2021.3062252",
    "mahlknecht2022eklt": "10.1109/LRA.2022.3187826",
    "xu2024tight": "10.1109/TRO.2023.3333108",
    "lu2024velometer": "10.15607/RSS.2024.XX.088",
    "ren2024normalflow": "10.1007/978-3-031-72992-8_7",
    "niu2025esvo2": "10.1109/TRO.2025.3548523",
    "guan2024plevio": "10.1109/TASE.2023.3324365",
    "wang2025stereo": "10.3390/s25030887",
    "klenk2024devo": "10.1109/3DV62453.2024.00036",
    "pledvins2026": "10.1109/IROS61738.2026.11777569",
    "maevio2025": "10.3390/s25237381",
    "longuet1980retinal": "10.1098/rspb.1980.0057",
    "weiss2012onboard": "10.1109/ICRA.2012.6225147",
    "mourikis2007msckf": "10.1109/ROBOT.2007.364024",
    "li2013consistent": "10.1177/0278364913481251",
    "bloesch2015rovio": "10.1109/IROS.2015.7353389",
    "forster2017preintegration": "10.1109/TRO.2016.2597321",
    "qin2018vins": "10.1109/TRO.2018.2853729",
    "kalman1960": "10.1115/1.3662552",
    "mehra1970": "10.1109/TAC.1970.1099422",
    "mohamed1999adaptive": "10.1007/s001900050236",
    "barshalom2001": "10.1002/0471221279",
    "huber1964": "10.1214/aoms/1177703732",
    "asil2025adaptive": "10.1007/s44196-025-00942-0",
    "zhang2018tutorial": "10.1109/IROS.2018.8593941",
    "efron1986bootstrap": "10.1214/ss/1177013815",
    "liu2019eventdriven": "10.1109/MSP.2019.2928127",
    "davies2018loihi": "10.1109/MM.2018.112130359",
}
ARXIV = {
    "sola2017quaternion": ("1711.02508", "Sol\\`a, Joan", "Quaternion kinematics for the error-state Kalman filter", 2017),
    "hagenaars2021snn": ("2106.01862", "Hagenaars, Jesse and Paredes-Vall\\'es, Federico and de Croon, Guido",
                         "Self-Supervised Learning of Event-Based Optical Flow with Spiking Neural Networks", 2021),
    "choi2025statistical": ("2510.01648", "Choi, Seungwon and Park, Donggyu and Hwang, Seo-Yeon and Kim, Tae-Wan",
                            "Statistical Uncertainty Learning for Robust Visual-Inertial State Estimation", 2025),
}


def fetch(item: tuple[str, str]) -> str:
    key, doi = item
    for k in range(5):
        try:
            with urllib.request.urlopen(f"https://api.crossref.org/works/{doi}", timeout=40) as r:
                m = json.load(r)["message"]
            break
        except OSError:
            time.sleep(2 + 3 * k)
    else:
        raise RuntimeError(f"could not resolve {doi}")
    kind = {"journal-article": "article", "monograph": "book", "book": "book"}.get(m["type"], "inproceedings")
    names = " and ".join(f"{a.get('family', a.get('name', ''))}, {a.get('given', '')}".strip(", ") for a in m["author"])
    f = {"author": names, "title": "{" + " ".join(html.unescape(m["title"][0]).split()) + "}",
         "year": m["issued"]["date-parts"][0][0]}
    if m.get("container-title"):
        f["journal" if kind == "article" else "booktitle"] = html.unescape(m["container-title"][0]).replace("&", "\\&").replace("Procedings", "Proceedings")
    for a, b in (("volume", "volume"), ("issue", "number"), ("page", "pages"), ("publisher", "publisher")):
        if m.get(a):
            f[b] = m[a]
    f["doi"] = doi
    return f"@{kind}{{{key},\n" + ",\n".join(f"  {k} = {{{v}}}" for k, v in f.items()) + "\n}\n"


def main() -> None:
    with cf.ThreadPoolExecutor(3) as ex:
        entries = list(ex.map(fetch, DOIS.items()))
    for key, (i, a, t, y) in ARXIV.items():
        entries.append(f"@misc{{{key},\n  author = {{{a}}},\n  title = {{{{{t}}}}},\n  year = {{{y}}},\n"
                       f"  eprint = {{{i}}},\n  archivePrefix = {{arXiv}},\n  note = {{Preprint}}\n}}\n")
    entries.append("@article{holm1979,\n  author = {Holm, Sture},\n  title = {{A Simple Sequentially Rejective Multiple Test "
                   "Procedure}},\n  journal = {Scandinavian Journal of Statistics},\n  year = {1979},\n  volume = {6},\n"
                   "  number = {2},\n  pages = {65--70},\n  url = {https://www.jstor.org/stable/4615733}\n}\n")
    out = Path(__file__).resolve().parents[1] / "docs" / "references.bib"
    out.write_text("% Generated by scripts/build_bibliography.py from Crossref metadata.\n\n" + "\n".join(entries))
    print(f"{len(entries)} entries -> {out}")


if __name__ == "__main__":
    main()
