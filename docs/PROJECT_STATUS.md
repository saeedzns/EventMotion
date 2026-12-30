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
| GitHub Actions | **not confirmed.** Runs had been queued without a runner since 18:45 UTC on 30 December 2026. The steps of the workflow were run by hand instead (first row). Current state: [Actions page](https://github.com/saeedzns/EventMotion/actions) |
| Container image | `Dockerfile` provided, **not built**: no Docker daemon in the development environment |
| Tag and GitHub release `v1.0.0` | **not published**: the development session has no permission for tags or releases. The owner can create them from `main` with `RELEASE_NOTES_v1.0.0.md` |

## Branches

Development takes place on `research/eventmotion-development`. It is merged into `main` with a merge commit; both branches are kept. History is never rewritten.

## Next steps

1. Owner: work through `OWNER_LEARNING_GUIDE.md` and reproduce one result.
2. Independent review of mathematics and code.
3. New recordings, a tuning objective that includes calibration, and shared noise settings for M3 and M4.
4. Event-triggered or spiking computation in the visual front end, where the cost lies, as a separate study with its own measurements.
