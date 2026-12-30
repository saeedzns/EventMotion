# Limitations

## Evidence

* **Corrected repetition.** The first evaluation was withdrawn because of a 25 ms timing error (`results/superseded`). The repetition used the same plan, but the first results on the test recordings were known. The secondary outcomes H2 and H3 differ between the two.
* **Two primary test recordings.** Both come from one room, one platform and one sensor. They support statements about these recordings, not about hexacopters or event cameras in general.
* **One real dataset.** The servers of DSEC and DAVIS240C could not be reached, so the planned cross-dataset experiment is incomplete.
* **Synthetic statistics.** The hypothesis tests with p-values use simulated recordings: ideal contrast thresholds, a planar scene, simplified noise. Significance there says nothing directly about real cameras.
* **Artificial degradation.** Event thinning, noise, jitter and outages are applied to real recordings. Real sensor faults are correlated in ways these operations do not reproduce.
* **Reference quality.** The MVSEC reference poses are filtered and lag the inertial data. The lag is estimated and corrected for scoring; the estimate is unreliable for `outdoor_night1`.
  Reference velocity comes from differentiated poses, so errors near the reference noise level cannot be resolved.

## Method

* **Start from rest.** The filter assumes zero initial velocity. The start and end of motion in each recording were found with reference data; a deployed system would need its own detection.
* **Planar scene.** One plane represents the scene in each window. Indoor scenes with depth structure violate this, and the resulting bias is not visible to the reliability indicators.
* **Scale depends on inertial excitation.** With a single camera, metric scale is observable only while the platform accelerates. At nearly constant velocity (typical for a car) it is not recoverable,
  whatever weighting is used.
* **Scene-distance prior.** The filter starts from a declared inverse distance (0.7 1/m for the hexacopter, 0.15 1/m for the car). This is domain knowledge that a deployment would need.
* **Velocity aiding only.** There is no map, no loop closure and no feature track across windows. Position and heading drift; full visual-inertial odometry systems solve a harder problem.
* **Heuristic reliability score.** Indicators are combined as a product with one exponent. References are development-set medians from one domain and need to be re-estimated for another camera or front end.
* **Tuning noise.** Development scores vary strongly between window phases. With 120 random draws and two recordings, differences between tuned models partly reflect luck in the search.
* **Lever arm.** The offset of a few centimetres between inertial sensor and camera is ignored.
* **Tuning and adaptation are confounded.** M3 and M4 were tuned separately, so their difference mixes noise settings and adaptation. An exploratory factorial separates them, but it was not part of the plan.

## Engineering

* Processing is offline on stored files. Timing was measured on one shared cloud machine; it is not an embedded benchmark, and **no energy was measured**.
* The implementation is Python with compiled kernels and has not been integrated with a live sensor.

## Verification

* Development and verification were carried out by an AI assistant. No independent person has reviewed the mathematics, code or conclusions yet (see `AUTHORSHIP_AND_PROVENANCE.md`).
* No comparison with published systems was run. Published numbers use other metrics and tasks and are not directly comparable.
