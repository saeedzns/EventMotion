# Research gap and positioning

**Does the proposed mechanism already exist?** In substance, yes. Scaling visual measurement covariance by quality indicators is established for
frame cameras [asil2025adaptive]; reliability-weighted and motion-adaptive event-inertial systems exist [pledvins2026, maevio2025]; innovation-based adaptation is decades old
[mehra1970]; and fusing normal-flow-type event constraints with an IMU for velocity is established [xu2024tight, lu2024velometer].

**Consequence.** EventMotion claims **no methodological novelty**. It is a *reproducible comparative evaluation and robustness investigation*.

**What the reviewed abstracts leave open** (and this project examines on a small scale):

1. *Rejection versus re-weighting.* Improvements from adaptive weighting are often reported for complete systems. We isolate one switch at a time: M2 to M3 adds only the gate, M3 to M4 adds only adaptation.
2. *Fair tuning.* The fixed-noise baseline receives the same tuning procedure and data as the adaptive filter.
3. *Calibration.* We report whether claimed velocity covariance matches the observed error, not only accuracy.
4. *Cost.* Accuracy is reported jointly with measured processing time.
5. *Failure.* We report conditions in which precision-type indicators cannot detect bias.

**Caveat.** The statement that these comparisons are "open" rests on a scoping search of abstracts, not on exhaustive full-text reading. It must not be cited as evidence of novelty.
