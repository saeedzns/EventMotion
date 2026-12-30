# Decision log

Decisions were taken by the AI assistant during autonomous development unless stated otherwise. None has been reviewed by the owner yet.

| # | Decision | Alternatives | Reason |
|---|---|---|---|
| 1 | Position the work as a comparative evaluation without a novelty claim | present the adaptive weighting as new | close prior work exists (`research_gap.md`) |
| 2 | Velocity-aiding error-state filter with an explicit scene plane | full visual-inertial odometry with features and map | isolates measurement weighting; small enough to verify and explain |
| 3 | Classical flow (plane fitting, Lucas-Kanade) | learned flow network | no training data questions, CPU only; the research question concerns fusion |
| 4 | Compress each window to 8 rows | stack all constraints in the filter | identical information, constant cost |
| 5 | MVSEC as the only real dataset | DAVIS240C, DSEC | the servers of the other two were unreachable |
| 6 | Hexacopter as primary scope, car as declared stress test | pool everything | development data showed that metric scale is not observable on the car |
| 7 | Correct the reference clock lag for scoring only | leave it; or give it to the estimator | leaving it penalises acceleration; giving it to the estimator would leak reference information |
| 8 | Primary metric: camera-frame velocity, normalised and capped | absolute trajectory error | position is unobservable; velocity needs no alignment |
| 9 | Diverged runs receive the cap | exclude them; average the finite part | exclusion would reward complete failure |
| 10 | Equal random-search budget for every model, three window phases, degraded development conditions | grid search per model on clean data | the first approach selected lucky, brittle settings |
| 11 | Front end chosen with the baseline M3 | choose with M4 | avoids favouring the proposed model |
| 12 | Redesign lock-out recovery (reset plane, reopen velocity, bounded influence, hold biases) | keep simple reset; soft gate only | only variant that returned from inertial upsets in the synthetic checks. Mean development log error 0.386 against 0.540 before; another variant averaged 0.310 but did not recover from upsets |
| 13 | Bridge inertial gaps with a recent mean | zero-order hold | one vibration sample held for 50 ms caused divergence |
| 14 | Add a synthetic confirmatory stratum | claim significance from two recordings | two pairs cannot support inference |
| 15 | Publish decimated series and 0.4 s event excerpts under CC BY-SA 4.0 | no derived data; full recordings | dashboard works without download; licence permits it with attribution |
| 16 | No neuromorphic extension; event-triggered updates (M5) only as exploratory condition | small spiking network | would not add evidence on the main question; listed as future work |
| 17 | Hosts allowed in the development environment | manual upload by the owner | approved by the owner on request; only the MVSEC server was finally needed |
| 18 | Withdraw freeze 1 after the timing defect; repeat tuning and evaluation unchanged | correct only the time stamp and keep the settings; keep freeze 1 with a note | settings had been tuned with the defect; the owner's brief requires a new versioned freeze |
| 19 | Keep the rule for choosing the front end although it switched to time surfaces | stay with count images | a rule applied only when convenient is not a rule |
