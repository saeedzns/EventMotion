# Release notes 1.0.0

First release.

* Event-based planar motion front end, 18-state error-state Kalman filter, models M0 to M5 and an innovation-adaptive comparator.
* Evaluation plan fixed in advance and frozen results (freeze 2): 1,698 estimator runs on real (MVSEC) and synthetic data.
* Research report, statistics, executive summary, slides, dashboard, notebook, learning guide.

### Corrected before release

* **Freeze 1 withdrawn.** Flow from count images carried a time stamp 25 ms too late. Tuning and evaluation were repeated with an unchanged plan. Old results: `results/superseded/v1`.
* Filter timing is measured from rest; the first version started in mid-flight.

**Main result:** the primary hypothesis is not supported. The adaptive filter changed velocity error by -30 % (95 % interval -38 % to +8 %) and +17 % (-2 % to +41 %) on two real flights, and had about twice the error on 12 synthetic recordings.

Results have not been independently reviewed. Continuous integration on GitHub had not started when this release was created; the same steps passed locally on Python 3.11 and 3.13.
