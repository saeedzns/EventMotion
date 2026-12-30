# Final audit

Critical review before release 1.0.0. It was carried out by the same AI assistant that wrote the project, so it is **not an independent review**. Its purpose is to look for the errors most likely in this kind of study.

| Question | Check | Outcome |
|---|---|---|
| Data leakage between development and test | test recordings appear only in `run_benchmark.py`, `evaluate_flow.py`, profiling and figures; tuning reads development recordings only | none found. Freeze 2 is a repetition: results of freeze 1 on the test recordings were known, but no choice used them |
| Reference data in the estimators | search for reference fields in the front end, inertial, estimation, fusion and uncertainty packages; test that estimator output does not change when reference data change | none found. Three uses outside the estimators are declared: recordings are cropped to the period of motion with the reference, M1 is scaled to the reference before scoring, and the clock lag is corrected for scoring |
| Coordinate transformations | synthetic scenes with known answer; gyroscope against reference rotation on every recording | consistent; the offset of a few centimetres between sensors is neglected |
| **Time stamps** | shift each flow measurement in time and find the best agreement with the reference on development and synthetic data | **defect found**: count-image flow was 25 ms late. Freeze 1 withdrawn, new regression test, complete repetition. After the fix, all front ends agree best within 10 ms of zero where the optimum is well defined |
| Trajectory alignment | rigid alignment for position error; no alignment for the primary velocity metric | correct; alignment declared for each metric |
| Scale ambiguity | observability analysis; car recordings | scale is lost at nearly constant velocity. Reported as failure, not removed |
| Fair baselines | identical measurements, 120 draws for each model, front end chosen with M3 | equal effort, but settings and adaptation are confounded. An exploratory factorial separates them |
| Covariance adaptation | strength zero reproduces fixed noise; bounds and monotonicity tested | correct implementation; the resulting filter is overconfident and reported as such |
| Numerical stability | propagation against dense and finite-difference versions; diverged runs counted | 53 diverged runs, all kept with the capped error |
| Overfitting to the benchmark | development score against test and synthetic results | probable for the settings of M4: tuned on two recordings, they do not transfer to synthetic scenes |
| Pseudoreplication | replicates averaged before testing; unit is the recording | correct |
| Misleading intervals | false-positive simulation; blocks of 5 s | intervals describe time variation within a recording, not a population of flights. Stated in the reports |
| Energy claims | text search | none made, none measured |
| Citations | keys checked by a test; records from Crossref or arXiv | four entries entered by hand; most papers read at abstract level only |
| Consistency of result files | checksums, recomputed statistics, numbers in documents compared by tests | consistent |
| Authorship statements | `AUTHORSHIP_AND_PROVENANCE.md` | assistance by AI and missing owner review are stated |
| Novelty | `research_gap.md` | no novelty claimed |

## What the audit could not cover

* Nobody other than the author of the code has read it.
* Only one real dataset was available, so nothing shows that the findings hold elsewhere.
* All runs used one machine type. Different hardware can change runs that are close to losing scale.
