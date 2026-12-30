# Dataset documentation

Facts below were read from the dataset pages or measured from the files during this project; the acquisition log is at the end.
Unknown entries are marked as such rather than filled from memory.

## Compatibility matrix

| | MVSEC (used) | Event Camera Dataset / DAVIS240C (not obtained) | DSEC (not obtained) |
|---|---|---|---|
| Citation | [zhu2018mvsec] | [mueggler2017dataset] | [gehrig2021dsec] |
| Platform | hexacopter indoors, car outdoors (also motorcycle, handheld) | hand-held, mostly indoors | car |
| Event sensor | DAVIS m346B stereo, 346 x 260 | DAVIS240C, 240 x 180 | higher-resolution stereo |
| Events and IMU | yes, same clock | yes | yes |
| Frames | yes (not used by any estimator here) | yes | yes |
| Pose reference | motion capture indoors; lidar odometry / Cartographer outdoors | motion capture | not a 6-DoF motion-capture reference |
| Depth reference | lidar-based, reference clock | no | disparity from lidar |
| Calibration | Kalibr `camchain` YAML, equidistant distortion | supplied | supplied |
| Format | ROS1 bags | text / ROS1 bags | HDF5 |
| Size of files used | 0.6 to 3.3 GB per indoor `data` bag; outdoor bags up to 27 GB | not measured | not measured |
| Licence | **CC BY-SA 4.0** (stated on the MVSEC page) | not verified | not verified |
| Redistribution here | raw data: none; small derived series under CC BY-SA 4.0 with attribution | none | none |
| Status | **evaluated** | **blocked**: server unavailable | **blocked**: server unavailable |

## Sequences and roles

Derived automatically by `scripts/prepare_sequences.py` (rule in the script header); exact values, clock lag and SHA-256 of the converted files are in
[`data/manifests/sequences.json`](../data/manifests/sequences.json).

| Sequence | Role | Duration (s) | Events (M) | RMS speed (m/s) | Clock lag (ms) |
|---|---|---|---|---|---|
| indoor_flying4 | development (hexacopter) | 16.0 | 7.9 | 0.70 | 62 |
| indoor_flying1 | development (hexacopter) | 66.5 | 13.9 | 0.44 | 62 |
| outdoor_day2 | development (car) | 58.9 | 51.7 | 8.37 | 40 |
| indoor_flying2 | test (hexacopter) | 75.8 | 24.9 | 0.52 | 60 |
| indoor_flying3 | test (hexacopter) | 88.1 | 23.9 | 0.64 | 62 |
| outdoor_day1 | test (car) | 99.4 | 46.8 | 5.14 | 46 |
| outdoor_night1 | test (car) | 99.9 | 44.3 | 7.84 | 42 |
| outdoor_night2 | test (car) | 99.9 | 43.7 | 8.18 | 14 |
| outdoor_night3 | test (car) | 99.9 | 38.6 | 7.16 | -8 |

Outdoor recordings are used only for their first 100 s because of their size. `scripts/fetch_mvsec.py` downloads the bag index plus the requested time range.

## Properties that matter for interpretation

1. **Clock lag.** Reference poses lag the sensor clock by about 60 ms indoors. The lag is estimated once per sequence by matching the
   gyroscope to the reference angular rate and is used **only** to align the reference for scoring. Estimators never see it. An uncorrected lag
   would add velocity error during acceleration for every model.
2. **Outdoor reference.** MVSEC documents a 2-D Cartographer solution for the car. Its roll, pitch and height are therefore not
   independent measurements. For `outdoor_night1` the residual of the lag fit is large (0.235 of the gyroscope variance, against below 0.02 elsewhere),
   so its reference or its synchronisation is less trustworthy; it stays in the evaluation and is flagged.
3. **Vibration.** The hexacopter accelerometer shows a standard deviation of up to about 17 m/s^2 in flight. This is a hard case for inertial propagation.
4. **Accelerometer scale.** The norm at rest is about 8.8 m/s^2 indoors instead of 9.81. The filter treats the difference as a vertical bias found from the first samples.
5. **Scene geometry.** Indoor depth ranges from about 0.4 to 4 m, so the single-plane model is violated.
6. **Depth coverage.** The first 100 s of the outdoor recordings contain no depth images in our conversion; flow accuracy is evaluated indoors only.
7. **Lever arm.** The few-centimetre offset between IMU and camera is ignored by the filter (see `limitations.md`).

## Synthetic data

`src/eventmotion/datasets/synthetic.py` renders a textured plane at 500 Hz and generates events by threshold crossing with
interpolated timestamps, threshold mismatch and Poisson noise, plus a 1 kHz IMU with bias and white noise. The scene satisfies the planar model exactly, so synthetic
results are **optimistic** and are always reported separately from real data.

## Acquisition log

* `rpg.ifi.uzh.ch`, `download.ifi.uzh.ch`, `dsec.ifi.uzh.ch`: connection resets or name-resolution failures on repeated attempts. Experiment J (cross-dataset) is therefore **incomplete**.
* MVSEC Google Drive mirror: download quota exceeded; the restriction was not circumvented.
* MVSEC official server (`visiondata.cis.upenn.edu`): succeeded. Checksums of complete bags were computed locally; the publisher provides none that we found.
* Zenodo and 4TU searches found no alternative with events, IMU and pose reference.
