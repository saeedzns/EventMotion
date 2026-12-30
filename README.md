# EventMotion

**Uncertainty-aware event-based egomotion estimation and adaptive visual-inertial sensor fusion under resource constraints**

An event camera reports brightness changes instead of images. EventMotion estimates how fast and in which direction such a camera moves by combining its events with an inertial sensor. It then asks a
practical question: does it help if the filter trusts each visual measurement according to its apparent quality?

> **Research question.** Can uncertainty-aware adaptive visual-inertial sensor fusion improve egomotion estimation under unreliable event-based visual conditions while maintaining competitive latency and
> computational efficiency?

**Short answer: not demonstrated.** The adaptive filter was more accurate on one real test flight and less accurate on the other, and both uncertainty intervals include zero. It was clearly worse on 12
synthetic recordings, and it claimed far more certainty than it had.

## Main findings

![Velocity error per recording](figures/per_sequence_error.png)

| Real test flight | Fixed noise + gate (M3) | Adaptive (M4) | Change | 95 % interval |
|---|---:|---:|---:|---:|
| indoor flying 2 | <!--err_M3_indoor_flying2-->0.59<!--/--> | <!--err_M4_indoor_flying2-->0.41<!--/--> | <!--h1_change_indoor_flying2-->-30 %<!--/--> | <!--h1_ci_indoor_flying2-->-38 % to +8 %<!--/--> |
| indoor flying 3 | <!--err_M3_indoor_flying3-->0.27<!--/--> | <!--err_M4_indoor_flying3-->0.32<!--/--> | <!--h1_change_indoor_flying3-->+17 %<!--/--> | <!--h1_ci_indoor_flying3-->-2 % to +41 %<!--/--> |

Values are velocity RMSE divided by the RMS speed: 0 is perfect, 1 means an error as large as the motion.

* **Pre-registered primary hypothesis:** <!--h1_verdict-->not supported (inconclusive)<!--/-->.
* **Synthetic data:** M4 had about twice the error of M3 (<!--H1s_change-->+105 %<!--/-->, worse on 11 of 12 recordings, Holm-adjusted p = <!--H1s_p_holm-->0.004<!--/-->).
* **Overconfidence:** the regions in which M4 claimed to find the true velocity with 90 % certainty contained it in <!--cov90_M4_hexacopter_nominal-->40 %<!--/--> of cases, those of M3 in <!--cov90_M3_hexacopter_nominal-->88 %<!--/-->.
* **What adaptation does:** in an exploratory analysis it changed nominal accuracy on real data hardly at all. It acted as a safety net: under intermittent degradation, mean error was <!--mean_M4_hexacopter_burst-->1.25<!--/--> for M4
  and <!--mean_M3_hexacopter_burst-->3.80<!--/--> for M3. Neither value is usable, and the simplest fusion filter without gate (M2) reached <!--mean_M2_hexacopter_burst-->0.88<!--/-->.
* **Where everything failed:** on car recordings, nearly every fusion filter lost metric scale. At nearly constant speed, one camera and an inertial sensor cannot determine it.
* **Cost:** <!--real_time_factor-->0.14<!--/--> s of processing per second of data on one CPU thread; median latency <!--latency_median_ms-->9.1<!--/--> ms per window.

These are the results of the second evaluation. The first one was withdrawn because of a timing error in the code; its answer to the primary question was the same ([details](results/superseded/README.md)).

All findings: [`reports/findings.md`](reports/findings.md). Numbers in this file are filled from [`results/frozen`](results/frozen) and checked by the tests.

## How it works

![Architecture](figures/architecture.png)

1. Events are grouped into 80 ms windows, and small image patches are tracked to obtain optical flow.
2. A robust fit turns the flow into eight numbers that describe motion relative to a plane.
3. An error-state Kalman filter predicts motion from the inertial sensor and corrects it with these numbers.
4. The adaptive filter scales the visual noise by five indicators: density, residual, inlier ratio, image coverage and temporal change. None of them uses reference data.

| Model | Description |
|---|---|
| M0 | inertial sensor only |
| M1 | events only (speed has no metric scale) |
| M2 | fusion with fixed visual noise |
| M3 | M2 plus a statistical outlier gate |
| **M4** | M3 plus adaptive visual noise |
| IAE | M3 with classical innovation-based adaptation |
| M5 | M4 that skips updates while it is certain (exploratory) |

No methodological novelty is claimed: related reliability weighting exists ([research gap](docs/research_gap.md)). The contribution is a reproducible, pre-registered comparison that includes its negative results.

## Data

* **Real:** [MVSEC](https://daniilidis-group.github.io/mvsec/) (Zhu et al., 2018, CC BY-SA 4.0). Development: indoor flying 1 and 4, outdoor day 2. Primary test: indoor flying 2 and 3. Stress test: outdoor day 1
  and night 1 to 3 (first 100 s).
* **Synthetic:** 12 random planar scenes, always reported separately.
* **Incomplete:** DSEC and the DAVIS240C dataset were not reachable, so there is no cross-dataset test.

Raw data are not in this repository. See [dataset documentation](docs/dataset_documentation.md) and [`data/README.md`](data/README.md).

## Installation

Python 3.11 or newer, no GPU.

```bash
git clone https://github.com/saeedzns/EventMotion && cd EventMotion
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,dashboard]"
```

## Quick start (no download)

```bash
pytest                                # tests, including the integrity of the frozen results
python experiments/smoke_test.py      # short end-to-end run on synthetic data
streamlit run dashboard/app.py        # dashboard on the frozen results
```

The [notebook](notebooks/01_walkthrough.ipynb) walks through the pipeline step by step.

![Dashboard](media/dashboard_overview.png)

## Reproduce the results

```bash
export EVENTMOTION_DATA=$PWD/data
python scripts/fetch_mvsec.py indoor_flying2 --root data/raw && python scripts/convert_mvsec.py indoor_flying2
python experiments/run_benchmark.py --stratum hexacopter --conditions nominal --out runs/check
```

All steps, including the full evaluation: [reproducibility guide](docs/reproducibility.md).

## Repository structure

```
src/eventmotion/   library: events, geometry, flow, inertial propagation, fusion, metrics, statistics
experiments/       tuning, benchmark, flow evaluation, profiling, analysis, figures
configs/           frozen evaluation plan and estimator settings
data/              manifests and instructions only
results/           frozen (confirmatory) and exploratory results
dashboard/         Streamlit application
docs/              protocol, mathematics, literature, limitations, learning guide
reports/           research report, statistics, executive summary
figures/, media/   figures and communication material
tests/, notebooks/, scripts/
```

## Documentation

| | |
|---|---|
| Research report | [PDF](reports/EventMotion_Research_Report.pdf), [Markdown](reports/EventMotion_Research_Report.md) |
| Executive summary | [PDF](reports/EventMotion_Executive_Summary.pdf) |
| Presentation, infographic, video | [slides](reports/EventMotion_Presentation.pptx), [infographic](media/infographic.png), [video](media/eventmotion_demo.mp4) |
| Statistics | [Statistical analysis](reports/Statistical_Analysis_Report.md) |
| Protocol | [Research protocol](docs/research_protocol.md), [experimental design](docs/experimental_design.md) |
| Background | [Mathematics](docs/mathematical_foundations.md), [literature](docs/literature_review.md), [architecture](docs/architecture.md) |
| Quality | [Verification](docs/verification_and_validation.md), [limitations](docs/limitations.md), [decisions](docs/DECISION_LOG.md), [final audit](docs/FINAL_AUDIT.md), [status](docs/PROJECT_STATUS.md) |
| Learning | [Owner learning guide](docs/OWNER_LEARNING_GUIDE.md) |

## Limitations

Two primary test flights from one room support no general claim. The filter assumes a planar scene and ignores the offset between camera and inertial sensor. Degradation was added artificially.
Energy was not measured, and no neuromorphic hardware was used. More in [limitations](docs/limitations.md).

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite MVSEC when using the derived data.

## Licence

Code: [MIT](LICENSE). Data derived from MVSEC (`results/frozen/series`, `dashboard/assets`, figures showing its events): CC BY-SA 4.0.

## Research and development transparency

The research direction comes from the repository owner. Code, experiments and documents were produced with an AI assistant and have not been independently reviewed. Details:
[authorship and provenance](docs/AUTHORSHIP_AND_PROVENANCE.md).
