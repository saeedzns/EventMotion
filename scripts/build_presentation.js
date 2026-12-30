// Build reports/EventMotion_Presentation.pptx from frozen results.
// Usage: python scripts/export_headline.py > numbers.json && node scripts/build_presentation.js numbers.json out.pptx
// Needs the Node package pptxgenjs.
const fs = require("fs"), path = require("path");
const pptxgen = require("pptxgenjs");
const n = JSON.parse(fs.readFileSync(process.argv[2]));
const out = process.argv[3] || "reports/EventMotion_Presentation.pptx";
const ROOT = path.resolve(__dirname, "..");
const fig = (f) => path.join(ROOT, f);
const THEME = { name: "EventMotion", headFontFace: "Arial", bodyFontFace: "Arial", colors: { dk1: "1A1A1A", lt1: "FFFFFF", dk2: "10141B", lt2: "F2F5F9",
  accent1: "257DE0", accent2: "F5722F", accent3: "00B894", accent4: "F2A900", accent5: "5B6675", accent6: "1757AC", hlink: "1757AC", folHlink: "5B6675" } };
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "EventMotion"; pres.author = "Saeed Zohoorian";
const C = pres.SchemeColor;
const title = { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.95, fontSize: 36, bold: true, color: C.text1, align: "left", valign: "top", margin: 0 }, text: "" } };
const note = { placeholder: { options: { name: "source", type: "body", x: 0.6, y: 6.95, w: 11, h: 0.3, fontSize: 11, color: C.accent5, margin: 0, valign: "middle" }, text: "" } };
const num = { x: 12.2, y: 6.95, w: 0.6, h: 0.3, fontSize: 11, color: C.accent5, align: "right" };
pres.defineSlideMaster({ title: "TITLE", background: { color: C.text2 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.9, w: 5.6, h: 1.0, fontSize: 54, bold: true, color: C.background1, align: "left", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.1, w: 5.3, h: 2.6, fontSize: 20, color: C.background2, margin: 0, valign: "top" }, text: "" } } ] });
pres.defineSlideMaster({ title: "TITLE_ONLY", background: { color: C.background1 }, objects: [title, note], slideNumber: num });
pres.defineSlideMaster({ title: "FIGURE_TEXT", background: { color: C.background1 }, objects: [title, note,
  { placeholder: { options: { name: "body", type: "body", x: 9.0, y: 1.7, w: 3.7, h: 4.9, fontSize: 16, color: C.text1, margin: 0, valign: "top" }, text: "" } } ], slideNumber: num });
const paras = (a) => a.map((t, i) => ({ text: t, options: { breakLine: i < a.length - 1, paraSpaceAfter: 12 } }));
const img = (s, f, x, y, w, pw, ph, alt) => s.addImage({ path: fig(f), x, y, w, h: (w * ph) / pw, altText: alt, objectName: alt });
const add = (section, masterName, t, src, notes) => { const s = pres.addSlide({ masterName, sectionTitle: section }); s.addText(t, { placeholder: "title" });
  if (src) s.addText(src, { placeholder: "source" }); s.addNotes(notes); return s; };
const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, color: C.text1, fontSize: 16, valign: "top", ...o });

pres.addSection({ title: "Question" });
let s = add("Question", "TITLE", "EventMotion", null, "The project asks whether a motion estimator improves when it weights event-camera measurements by their observed quality. Results are from freeze 2, a corrected repetition. They have not been independently reviewed. The picture shows real events from MVSEC, CC BY-SA 4.0.");
s.addText("Does it help to trust an event camera less when its data look poor?", { placeholder: "body" });
s.addImage({ data: "image/png;base64," + n.events_png, x: 6.6, y: 0, w: 9.98, h: 7.5, altText: "Real camera events", objectName: "Events", sizing: { type: "crop", x: 1.6, y: 0, w: 6.73, h: 7.5 } });

s = add("Question", "TITLE_ONLY", "The answer: not demonstrated", "Velocity RMSE divided by RMS speed. 95 % bootstrap intervals over time blocks (real) or recordings (simulated).", "H1 required an improvement on both recordings with intervals below zero. The recordings disagree in direction. On synthetic data the adaptive filter had about twice the error, Holm-adjusted p = " + n.H1s_p_holm + ".");
[["Real flight 1", n.h1_change_indoor_flying2, "Interval " + n.h1_ci_indoor_flying2], ["Real flight 2", n.h1_change_indoor_flying3, "Interval " + n.h1_ci_indoor_flying3], ["12 simulated recordings", n.H1s_change, "Interval " + n.H1s_ci]].forEach(([a, b, c], i) => {
  const x = 0.6 + i * 4.13;
  s.addShape(pres.ShapeType.roundRect, { x, y: 1.9, w: 3.83, h: 2.9, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Card " + (i + 1) });
  text(s, a, { x: x + 0.3, y: 2.15, w: 3.3, h: 0.4, bold: true, objectName: "Card label" });
  text(s, b, { x: x + 0.3, y: 2.7, w: 3.3, h: 1.1, fontSize: 54, bold: true, color: i == 0 ? C.accent6 : C.text1, objectName: "Card value" });
  text(s, c, { x: x + 0.3, y: 4.05, w: 3.3, h: 0.4, objectName: "Card interval" });
});
text(s, "Change in velocity error of the adaptive filter compared with an equally tuned filter with fixed noise and outlier rejection. Negative is better.", { x: 0.6, y: 5.2, w: 11.5, h: 0.9, fontSize: 18, objectName: "Explanation" });

pres.addSection({ title: "Method" });
s = add("Method", "TITLE_ONLY", "Five indicators rate each measurement", "Reference data are used for scoring only.", "Events become images, tracked patches give optical flow, and a planar model compresses it to eight numbers. The Kalman filter fuses them with inertial data. The adaptive filter scales the visual noise by five indicators. None uses reference data.");
img(s, "figures/architecture.png", 1.1, 1.5, 11.1, n.sizes.architecture[0], n.sizes.architecture[1], "System architecture");

s = add("Method", "TITLE_ONLY", "The test was specified in advance", "Protocol, plan and settings: docs/research_protocol.md, configs/", "One error of 25 milliseconds was found after the first evaluation. The first results were withdrawn and archived. Tuning and evaluation were repeated with the same rules. Because the first results were known, this is a corrected repetition and not an untouched first test.");
[["Develop", "3 recordings for tuning. Each filter received 120 random settings."], ["Freeze", "Hypotheses, metrics, settings and decision rule were committed before testing."], ["Test", n.runs + " runs: 2 flights, 4 car drives, 12 simulated scenes, many faults."], ["Correct", "A timing error withdrew the first results. Everything was repeated by the same rules."]].forEach(([a, b], i) => {
  const x = 0.6 + i * 3.1;
  s.addShape(pres.ShapeType.ellipse, { x, y: 2.1, w: 0.75, h: 0.75, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: "Step circle " + (i + 1) });
  text(s, String(i + 1), { x, y: 2.1, w: 0.75, h: 0.75, align: "center", valign: "middle", bold: true, fontSize: 20, color: C.background1, objectName: "Step number" });
  text(s, a, { x, y: 3.1, w: 2.7, h: 0.45, bold: true, fontSize: 22, objectName: "Step title" });
  text(s, b, { x, y: 3.65, w: 2.7, h: 1.8, objectName: "Step text" });
});

pres.addSection({ title: "Results" });
const FT = (t, f, k, body, src, notes, w = 8.0) => { const [pw, ph] = n.sizes[k];
  if (pw / ph > 2.5) {  // wide figure: full width, text in columns below
    const s = add("Results", "TITLE_ONLY", t, src, notes); img(s, f, 0.6, 1.4, 12.1, pw, ph, t);
    body.forEach((b, i) => text(s, b, { x: 0.6 + i * 4.13, y: 1.65 + (12.1 * ph) / pw, w: 3.8, h: 1.1, objectName: "Point " + (i + 1) })); return s; }
  const s = add("Results", "FIGURE_TEXT", t, src, notes); img(s, f, 0.6, 1.7, w, ...n.sizes[k], t); s.addText(paras(body), { placeholder: "body" }); return s; };
FT("No consistent gain on real flights", "figures/per_sequence_error.png", "per_sequence_error", ["Outlier rejection (M3 against M2) more than halves the error on both flights.", "Adaptive weighting (M4) is better once and worse once.", "On the car, almost every fusion filter loses metric scale."], "10 is the cap and includes diverged runs.", "Nearly all of the difference on indoor flying 2 comes from the last five seconds of the flight. At nearly constant speed, scale cannot be observed with one camera and an inertial sensor.");
FT("The adaptive filter is too sure of itself", "figures/calibration.png", "calibration", ["Regions claimed to hold the truth in 90 % of cases held it in " + n.cov90_M4_hexacopter_nominal + ".", "The fixed filter reached " + n.cov90_M3_hexacopter_nominal + ".", "Tuning only for accuracy rewarded noise levels that were too small."], "Nominal condition.", "Coverage below the diagonal means overconfidence. On synthetic data all gated filters are overconfident, M4 most of all.");
FT("Adaptation limits damage, no more", "figures/posthoc_factorial.png", "posthoc_factorial", ["With good data and good settings, adaptation changes little.", "With intermittent faults in real data, error falls from " + n.post_hexacopter_burst_M3_off + " to " + n.post_hexacopter_burst_M3_on + ". That is still as large as the motion.", "It repairs only part of badly tuned noise settings."], "Exploratory analysis, designed after the first evaluation.", "The factorial varies noise settings and adaptation independently. It generates explanations and tests no hypothesis.");
FT("Heavy event loss breaks the gated filters", "figures/robustness.png", "robustness", ["Half the events, noise, clock offsets and 2 s outages are tolerated.", "With 10 % of the events, M3 and M4 fail.", "The simplest fusion filter (M2) is inaccurate but survives."], "Geometric mean over two real recordings.", "Degradation was added to real recordings. Processing needs " + n.real_time_factor + " seconds per second of data on one CPU thread. Energy was not measured.");

pres.addSection({ title: "Conclusion" });
s = add("Conclusion", "TITLE_ONLY", "What this means and what comes next", "Report, code and data: github.com/saeedzns/EventMotion", "Two flights from one room support no general claim. A second real dataset could not be downloaded. The results await independent review.");
[["Take away", ["Honest base noise and simple outlier rejection mattered more than adaptive weighting.", "Compare filters with identical noise settings, or tuning is mistaken for method."]], ["Limits", ["Two primary flights, one room, one dataset.", "Planar scene model and artificial faults.", "No independent review and no energy measurement yet."]], ["Next", ["Tune for calibration as well as accuracy.", "Repeat on new recordings from a second dataset.", "Detect when scale cannot be observed."]]].forEach(([a, b], i) => {
  const x = 0.6 + i * 4.13;
  s.addShape(pres.ShapeType.roundRect, { x, y: 1.8, w: 3.83, h: 4.3, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: a + " card" });
  text(s, a, { x: x + 0.3, y: 2.1, w: 3.2, h: 0.45, bold: true, fontSize: 22, objectName: a + " title" });
  text(s, paras(b), { x: x + 0.3, y: 2.8, w: 3.25, h: 3.1, objectName: a + " text" });
});
(async () => { await pres.writeFile({ fileName: out }); if (process.env.APPLY_THEME) await require(process.env.APPLY_THEME).applyTheme(out, THEME); console.log(out); })();
