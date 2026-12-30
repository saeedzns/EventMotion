# EventMotion: executive summary

**Question.** Does a motion estimator that combines an event camera with an inertial sensor become more accurate when it trusts each visual measurement according to its apparent quality?

**Answer.** This study does not demonstrate it. The adaptive filter was better on one real test flight and worse on the other; both differences are within the uncertainty. On 12 simulated recordings its error was about twice as large.

| Real test flight | Fixed noise + gate | Adaptive | Change | 95 % interval |
|---|---:|---:|---:|---:|
| indoor flying 2 | <!--err_M3_indoor_flying2-->0.59<!--/--> | <!--err_M4_indoor_flying2-->0.41<!--/--> | <!--h1_change_indoor_flying2-->-30 %<!--/--> | <!--h1_ci_indoor_flying2-->-38 % to +8 %<!--/--> |
| indoor flying 3 | <!--err_M3_indoor_flying3-->0.27<!--/--> | <!--err_M4_indoor_flying3-->0.32<!--/--> | <!--h1_change_indoor_flying3-->+17 %<!--/--> | <!--h1_ci_indoor_flying3-->-2 % to +41 %<!--/--> |

*Velocity error divided by the typical speed: 0 is perfect, 1 is as large as the motion.*

![Velocity error](../figures/per_sequence_error.png)

## What was learned

* **The adaptive filter is overconfident.** Regions that should contain the true velocity in 90 % of cases contained it in <!--cov90_M4_hexacopter_nominal-->40 %<!--/-->. For the fixed-noise filter the figure was <!--cov90_M3_hexacopter_nominal-->88 %<!--/-->.
* **Adaptation is a safety net, not an improvement.** It limited errors during short periods of degraded data (<!--mean_M4_hexacopter_burst-->1.25<!--/--> against <!--mean_M3_hexacopter_burst-->3.80<!--/-->), but not to a useful level.
* **Simple outlier rejection helped more** than adaptive weighting under normal conditions.
* **Nearly all variants failed on a car**, where constant speed hides the metric scale from this kind of sensor.
* **Computation is not the limit:** <!--real_time_factor-->0.14<!--/--> s per second of data on one CPU thread.

## How far the results can be trusted

The plan was fixed in advance and every result is reported. A timing error forced a complete repetition with the same plan; the main answer did not change. The real evidence comes from two flights in one room, and a second dataset could not be downloaded.
Code and analysis were produced with an AI assistant and await independent review. Energy use was not measured.

## Recommended next step

Tune the filters for honest uncertainty as well as accuracy, share noise settings between both filters, and repeat the comparison on new recordings.
