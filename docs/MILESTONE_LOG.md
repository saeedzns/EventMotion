# Milestone log

All work was done by an AI assistant following the owner's written brief. Times are UTC. "Risk" lists what remained open at the end of the milestone.

## M0 Repository and environment audit
* **Objective:** know the starting point. **Work:** repository contained one README; Python 3.13, 4 CPU cores, 15 GB memory, no GPU; dataset hosts were blocked and then allowed by the owner.
* **Verification:** clone, branch and push permissions tested (branches: yes; tag pushes through git: refused). **Blockers:** DSEC and DAVIS240C servers unreachable.
* **Decision:** MVSEC as the only real dataset. **Risk:** no cross-dataset test. **Commit:** `280a984` (initial).

## M1 Scientific foundations
* **Work:** literature review, evidence matrix, bibliography taken from Crossref (four entries by hand), mathematical foundations, dataset assessment. **Files:** `docs/`, `scripts/build_bibliography.py`.
* **Verification:** citation keys tested. **Decision:** no novelty claim. **Risk:** most papers read at abstract level only. **Commits:** `47d8655`, `aa8b50b`.

## M2 Data pipeline
* **Work:** own ROS-bag reader, conversion, calibration, event windows, representations, perturbations, sequence manifest. **Files:** `src/eventmotion/{datasets,events}`, `data/manifests`.
* **Verification:** round trip of a hand-built bag; gyroscope against reference rotation. **Result:** reference poses lag the inertial data; the lag is corrected for scoring only.
* **Risk:** lag estimate unreliable for outdoor night 1. **Commits:** `4ee05eb`, `f7129e0`, `aa8b50b`.

## M3 Optical flow and visual motion
* **Work:** plane fitting, Lucas-Kanade on three representations, robust planar motion fit. **Files:** `src/eventmotion/{optical_flow,geometry,estimation}`.
* **Verification:** synthetic scenes with known flow; lidar-based flow. **Defect fixed:** voxel flow 18 % too slow. **Commit:** `0fca501`.

## M4 Inertial estimation
* **Work:** strapdown propagation, 18-state error dynamics, bias models. **Files:** `src/eventmotion/imu`. **Verification:** Jacobians against finite differences; sparse against dense propagation.
* **Commits:** `cd63e7e`, `cbb9932`.

## M5 Standard sensor fusion
* **Work:** M0 to M3, iterated update, innovation gate with lock-out recovery. **Files:** `src/eventmotion/fusion`. **Verification:** information-form comparison, upset and outage tests.
* **Decision:** recovery redesigned after a rehearsal on development data. **Risk:** gate behaviour depends on tuning. **Commits:** `cd63e7e`, `fd4345a`.

## M6 Adaptive fusion
* **Work:** five indicators, multiplier, innovation-adaptive comparator, event-triggered variant. **Files:** `src/eventmotion/fusion`, `src/eventmotion/uncertainty`.
* **Verification:** reference point, monotonicity, bounds, zero strength equals fixed noise. **Commit:** `cd63e7e`.

## M7 Experimental evaluation
* **Work:** tuning on development data, full rehearsal, protocol freeze, confirmatory runs, flow evaluation, profiling. **Files:** `experiments/`, `configs/`, `results/`.
* **Verification:** the protocol commit was pushed before any estimator ran on a test recording. **Commits:** `ab4c6ba` (freeze 1).
* **Defect found later:** a 25 ms timing error. Freeze 1 withdrawn, tuning and evaluation repeated. **Commits:** `12a9d20` (freeze 2 settings) and the following one (results).

## M8 Statistical analysis
* **Work:** block bootstrap, sign-flip tests with Holm correction, calibration, indicator correlations, exploratory factorial, failure analysis. **Files:** `experiments/analyse.py`, `experiments/posthoc_factorial.py`, `reports/`.
* **Verification:** statistics recomputed by tests; false-positive simulation. **Result:** H1 not supported; H3, H6, H7 supported; H1s, H4, H5 significant against M4; H2 not supported.
* **Risk:** two primary recordings; settings and adaptation confounded.

## M9 Dashboard and communication
* **Work:** eight-page dashboard, 14 figures, infographic, social preview, slides, video. **Files:** `dashboard/`, `figures/`, `media/`, `reports/EventMotion_Presentation.pptx`.
* **Verification:** every page run by automated tests and viewed; displayed numbers come from `results/frozen`.

## M10 Documentation and learning guide
* **Work:** report, executive summary, statistics, reproducibility and learning guide. **Verification:** numbers in documents compared with frozen values; links and citation keys tested.
* **Outstanding:** all learning activities of the owner.

## M11 Final verification and publication
* **Work:** audit (`FINAL_AUDIT.md`), test of a fresh clone, merge into `main`. Tag and GitHub release `v1.0.0` published by the owner (the development session had no permission). **CI:** passed on both branches. Four intermediate development commits failed (`a07d7a6`: two lint errors; `ab4c6ba`, `d704514`, `12a9d20`: links to figures and results that were not yet committed). **Result:** see `PROJECT_STATUS.md`.
