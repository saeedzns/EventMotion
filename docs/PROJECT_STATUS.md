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

## Branches

Development takes place on `research/eventmotion-development`. It is merged into `main` with a merge commit; both branches are kept. History is never rewritten.

## Next steps

1. Owner: work through `OWNER_LEARNING_GUIDE.md` and reproduce one result.
2. Independent review of mathematics and code.
3. New recordings, a tuning objective that includes calibration, and shared noise settings for M3 and M4.
4. Event-triggered or spiking computation in the visual front end, where the cost lies, as a separate study with its own measurements.
