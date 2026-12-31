# Project status

Version 1.0.0, 30 December 2026.

| Area | Engineering | Empirical validation |
|---|---|---|
| Event processing, flow, planar motion | complete, tested | validated on synthetic data and lidar-based flow |
| Inertial propagation and fusion (M0 to M5, IAE) | complete, tested | evaluated on 6 real and 12 synthetic recordings |
| Robustness and ablations | complete | complete for the hexacopter; car as nominal stress test only |
| Statistics | complete | primary hypothesis **not supported** |
| Cross-dataset test (DSEC, DAVIS240C) | converters not written | **incomplete**: servers unreachable |
| Energy | not implemented | **not measured** |
| Neuromorphic extension | not implemented | future work |
| Dashboard, report, media | complete | numbers checked against frozen results |
| Independent review | none | **outstanding** |
| Owner validation and learning | guide available | **outstanding** |

## Verification of the release

| Check | Result |
|---|---|
| Fresh clone, installation, lint, tests, smoke test | passed on Python 3.11 and 3.13 (112 tests each) |
| Level 2 of `reproducibility.md` (download, conversion, nominal runs of indoor flying 2) | checksums identical; all 54 estimator runs within 0.0003 % of the frozen velocity error, on the same machine type |
| GitHub Actions | passed on both branches with Python 3.11 and 3.13: `main` at [`4cdba5b`](https://github.com/saeedzns/EventMotion/actions/runs/52836134130), development at [`04d32fd`](https://github.com/saeedzns/EventMotion/actions/runs/52836128146). Runs were delayed by a GitHub incident on 30 December 2026. Four earlier development commits failed; see `MILESTONE_LOG.md` |
| Container image | `Dockerfile` provided, **not built**: no Docker daemon in the development environment |
| Tag and GitHub release `v1.0.0` | [published](https://github.com/saeedzns/EventMotion/releases/tag/v1.0.0) by the owner on 31 December 2026; the tag points to `79c027b`, the tested state of `main` |

## Branches

Development takes place on `research/eventmotion-development`. It is merged into `main` with a merge commit; both branches are kept. History is never rewritten.

## Next steps

1. Owner: work through `OWNER_LEARNING_GUIDE.md` and reproduce one result.
2. Independent review of mathematics and code.
3. New recordings, a tuning objective that includes calibration, and shared noise settings for M3 and M4.
4. Event-triggered or spiking computation in the visual front end, where the cost lies, as a separate study with its own measurements.
