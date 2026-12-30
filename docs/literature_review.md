# Structured literature review

**Search date:** 2026-12-30. **Sources:** Crossref, OpenAlex and arXiv APIs plus one general web search. **Method:** seed
papers named in the project brief, keyword queries on event-based flow, event-inertial odometry and adaptive covariance, then
title/abstract screening. **Verification:** all bibliographic fields in [`references.bib`](references.bib) except those of four entries come from Crossref by DOI
(`scripts/build_bibliography.py`); three arXiv preprints and Holm (1979, no DOI) were entered by hand.

**Depth of reading.** Titles, venues, authors and abstracts were checked; most full texts are behind paywalls or on hosts that this
environment could not reach. Statements below are restricted to what abstracts or standard textbook knowledge support. This is a scoping review,
not a systematic review, and the owner should read the key papers in full before citing them for details.

## 1. Sensor and representations
The DVS [lichtsteiner2008dvs] and DAVIS [brandli2014davis] report asynchronous log-intensity changes; the survey by Gallego et al.
[gallego2022survey] covers principles, noise, representations and algorithms. Time surfaces were popularised for recognition by HOTS [lagorce2017hots];
voxel grids are standard inputs to learned methods [zhu2019unsupervised, gehrig2021eraft].

## 2. Event-based optical flow
Local plane fitting on the surface of active events gives normal flow [benosman2014flow]. Rueckauer and Delbruck compared nine
local methods for accuracy and cost, using gyroscope-derived ground truth for rotation [rueckauer2016flow]; we reuse that idea. Contrast maximisation
aligns events along candidate motions [gallego2018cmax, shiba2022secrets] and estimates angular velocity [gallego2017angular]. Learned approaches
include EV-FlowNet [zhu2018evflownet] and E-RAFT [gehrig2021eraft], and spiking networks [hagenaars2021snn].

## 3. Event-based and event-inertial odometry
Zhu et al. [zhu2017evio] introduced a filter-based event-inertial method and Rebecq et al. [rebecq2017evio] a keyframe optimisation. Continuous-time
fusion [mueggler2018continuous], events + frames + IMU [vidal2018ultimate, mahlknecht2022eklt], point-line features [guan2024plevio], stereo
systems [zhou2021esvo, niu2025esvo2, wang2025stereo] and learned event odometry [klenk2024devo] followed.

**Closest in observation model.** Xu et al. [xu2024tight] and Lu et al. [lu2024velometer] fuse events and IMU to estimate *velocity*
directly, without a persistent map; Ren et al. [ren2024normalflow] recover motion and structure from event-based normal flow. EventMotion's use of
normal flow and IMU for velocity belongs to this family.

## 4. Visual-inertial estimation
MSCKF [mourikis2007msckf], consistency analysis [li2013consistent], ROVIO [bloesch2015rovio], preintegration [forster2017preintegration] and VINS-Mono [qin2018vins] define the
established toolset; error-state conventions follow Solà [sola2017quaternion]. Weiss et al. [weiss2012onboard] address onboard visual-inertial state estimation and self-calibration.

## 5. Adaptive and robust filtering
Innovation-based noise identification dates to Mehra [mehra1970]; the INS/GPS formulation of Mohamed and Schwarz [mohamed1999adaptive] is a common reference.
Innovation gating is textbook material [barshalom2001].

**Closest in adaptation mechanism.**
* Asil and Nasibov [asil2025adaptive]: visual measurement covariance in an error-state filter adapted by image entropy, intensity variation, blur and inference quality (frame camera).
* PLED-VINS [pledvins2026]: adaptive weighting from temporal and geometric reliability of event features in an event-inertial SLAM system.
* MA-EVIO [maevio2025]: motion-aware adaptive fusion of events, frames and IMU, evaluated on DAVIS240C and VECtor.
* Choi et al. [choi2025statistical]: online learning of measurement uncertainty from multi-view consistency (preprint).

## 6. Datasets and evaluation
Event Camera Dataset [mueggler2017dataset], MVSEC [zhu2018mvsec], DSEC [gehrig2021dsec], TUM-VIE [klenk2021tumvie], VECtor [gao2022vector] and M3ED [chaney2023m3ed]; see
[`dataset_documentation.md`](dataset_documentation.md). Trajectory metrics follow Zhang and Scaramuzza [zhang2018tutorial].

## 7. Neuromorphic and resource-aware perception
Event-driven processing motivates sparse computation [liu2019eventdriven] and neuromorphic processors such as Loihi [davies2018loihi]. EventMotion runs on a conventional
CPU and makes no energy claim.
