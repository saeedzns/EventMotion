# Changelog

## 1.0.0 (2026-12-30)

First release.

* Event-based planar motion front end, 18-state error-state Kalman filter, models M0 to M5 and an innovation-adaptive comparator.
* Evaluation plan fixed in advance and frozen results (freeze 2): 1,698 estimator runs on real (MVSEC) and synthetic data.
* Research report, statistics, executive summary, slides, dashboard, notebook, learning guide.

### Corrected before release

* **Freeze 1 withdrawn.** Flow from count images carried a time stamp 25 ms too late. Tuning and evaluation were repeated with an unchanged plan. Old results: `results/superseded/v1`.
* Filter timing is measured from rest; the first version started in mid-flight.
