# Reproducibility

Three levels, from cheap to complete.

## 1. Without any dataset (minutes)

```bash
git clone https://github.com/saeedzns/EventMotion && cd EventMotion
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,dashboard]"        # or: pip install -r requirements.txt (exact versions used, Python 3.13)
pytest                                   # mathematics, estimators, checksums, documentation, dashboard
python experiments/smoke_test.py         # end-to-end run on two short synthetic recordings
streamlit run dashboard/app.py           # frozen results
python experiments/make_figures.py       # all figures from results/frozen
```

The synthetic stratum of the frozen evaluation also needs no download:

```bash
python experiments/run_benchmark.py --stratum synthetic --out runs/check
```

## 2. One real recording (about 3 GB download)

```bash
export EVENTMOTION_DATA=$PWD/data
python scripts/fetch_mvsec.py indoor_flying2 --root data/raw
python scripts/convert_mvsec.py indoor_flying2
sha256sum data/processed/indoor_flying2/events_t.npy      # compare with data/manifests/sequences.json
python experiments/run_benchmark.py --stratum hexacopter --conditions nominal --out runs/check
```

Jobs for recordings that are not present fail with a message; the others are stored.

## 3. Everything

```bash
for s in indoor_flying1 indoor_flying2 indoor_flying3 indoor_flying4; do
  python scripts/fetch_mvsec.py $s --root data/raw && python scripts/convert_mvsec.py $s; done
for s in outdoor_day1 outdoor_day2 outdoor_night1 outdoor_night2 outdoor_night3; do
  python scripts/fetch_mvsec.py $s --root data/raw --seconds 100 && python scripts/convert_mvsec.py $s --seconds 100; done
python scripts/prepare_sequences.py
python experiments/tune.py --stage frontend                                   # exploratory, optional
python experiments/run_benchmark.py --out runs/confirmatory
python experiments/evaluate_flow.py --sequences indoor_flying2 indoor_flying3 --out runs/flow
python experiments/profile_compute.py --out runs/profile                       # on an otherwise idle machine
python experiments/analyse.py --runs runs --out /tmp/frozen_check
```

## Figures, documents and media

```bash
python experiments/make_figures.py && python scripts/update_numbers.py        # figures; numbers in README and reports
python scripts/build_pdf.py reports/EventMotion_Research_Report.md --citations # needs pandoc and Chromium
python scripts/build_pdf.py reports/EventMotion_Executive_Summary.md --compact
python scripts/build_media.py && python scripts/build_demo_video.py            # need Chromium and ffmpeg
python scripts/export_headline.py > /tmp/n.json && node scripts/build_presentation.js /tmp/n.json   # needs pptxgenjs
```

## What to expect

* Random numbers are seeded and the code is deterministic on one machine and one set of library versions.
* **Results can differ across machines.** The filters are sensitive: rounding differences in OpenCV or BLAS can change a run in which the filter is close to losing scale.
  Compare geometric means over replicates and the qualitative ordering, not single runs.
* Timing depends on hardware. The frozen environment is recorded in `results/frozen/manifest.json`.

## Integrity

`results/frozen/manifest.json` stores the commit used for the runs, configuration hashes, library versions, seeds, failure counts and SHA-256 of every result file. `pytest` verifies them, and
checks that marked numbers in README and reports equal the frozen values. A new freeze needs `--replace --reason` and keeps the history.
