# Experimental design

The binding plan is [`research_protocol.md`](research_protocol.md); the machine-readable version is [`configs/benchmark.yaml`](../configs/benchmark.yaml). This page explains the reasoning.

| Experiment | Question | Manipulation | Data | What stays fixed |
|---|---|---|---|---|
| A Nominal | How accurate are the models? | none | real hexacopter, real car, synthetic | everything |
| B Density | How few events suffice? | random thinning to 50, 25, 10, 5 % | hexacopter | estimator settings |
| C Noise | Effect of noise and intermittent degradation | 1 and 5 Hz/pixel noise, 5 ms jitter, 3 s of heavy degradation every 8 s | hexacopter, synthetic | estimator settings |
| D Visual conditions | Low light and texture | real night drives; sparse, repetitive and striped textures | car, synthetic | estimator settings |
| E Outages | Drift and recovery without vision | 0.5, 1, 2 s every 10 s | hexacopter, synthetic | flow measurements outside outages |
| F Inertial | Which IMU errors matter? | extra noise, bias, 20 % sample loss | hexacopter | visual measurements |
| G Clock offset | How exact must synchronisation be? | ±5, 10, 20, 50 ms | hexacopter | both sensor streams |
| H Processing | Window choice, update rate, cost | 30/50/80 ms, 15,000-event windows, half and quarter update rate; timing | hexacopter | estimator settings |
| I Cross-sequence | Does tuning transfer? | tuning and test recordings are disjoint | all | settings |
| J Cross-dataset | Does it transfer to other sensors? | **not performed**, data unavailable | none | |

## Why these choices

* **Camera-frame velocity as primary metric.** The estimator observes velocity, not position. Position error mostly reflects accumulated heading and scale drift and depends on alignment choices.
* **Three window phases.** Development showed that starting the first window a few milliseconds later can change the error several-fold. One run per condition would report luck.
* **Perturbing real data.** Artificial thinning and noise change one factor at a time on real motion. They are not a full sensor simulation: real low light also changes latency and bandwidth.
* **Synthetic stratum.** Real data offers two primary recordings, too few for inference. Twelve random synthetic recordings allow a proper paired test of the *mechanism*, at the price of realism.
* **Equal tuning budgets.** Each model saw the same number of random settings. M4 has one more parameter, so its budget per dimension is slightly smaller, which works against it.
* **Car as stress test.** Development data showed loss of scale at nearly constant speed. Declaring this beforehand avoids presenting an expected failure as a surprise, or hiding it.

## Threats to validity

*Internal*: perturbation seeds are shared across models (paired design). *External*: one building, one vehicle type and one sensor for the primary data. *Construct*: the normalised error weights fast
motion more. *Statistical*: blocks of 5 s may still be correlated, so intervals can be too narrow.
