// docs/presentation/build_deck.js — builds docs/presentation/optical_flow_lookaway.pptx
//   NODE_PATH=<dir with pptxgenjs> node docs/presentation/build_deck.js <path to apply_theme.js>
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.argv[2]);

const HERE = __dirname;
const A = (f) => path.join(HERE, "assets", f);
const OUT = path.join(HERE, "optical_flow_lookaway.pptx");

const THEME = {
  name: "Look-away",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "222222", lt1: "FFFFFF", dk2: "1F3A5F", lt2: "F1F3F6",
    accent1: "D2781E", accent2: "1F5FA6", accent3: "1E8C5A", accent4: "C0392B",
    accent5: "7A7A7A", accent6: "7B2D8B", hlink: "1F5FA6", folHlink: "7B2D8B",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.author = "Mohamed Hiba";
pres.title = "Using Optical Flow to Improve Webcam Look-Away Detection";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

const W = 13.333, M = 0.6;

pres.defineSlideMaster({
  title: "TITLE",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.0, w: 6.6, h: 1.9, fontSize: 38, bold: true,
      color: C.text2, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.1, w: 6.6, h: 1.6, fontSize: 18,
      color: C.text1, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  slideNumber: { x: W - 1.1, y: 7.0, w: 0.6, h: 0.3, fontSize: 11, color: C.accent5, align: "right" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.4, w: W - 2 * M, h: 0.9, fontSize: 32, bold: true,
      color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});

const RUBRIC = ["Problem statement", "Related work", "Proposed approach", "Results and analysis", "Conclusions"];
function progress(s, section) {
  // footer: the five rubric sections, the current one highlighted (tells the audience where we are)
  RUBRIC.forEach((r, i) => {
    const cur = r === section;
    s.addText((i + 1) + "  " + r, { isTextBox: true, x: M + i * 2.2, y: 6.95, w: 2.15, h: 0.32, fontSize: 11, margin: 0,
      bold: cur, color: cur ? C.accent1 : C.accent5, valign: "middle", objectName: "progress-" + i });
  });
}
const SCRIPT = {
 "TITLE": "[0:00 to 0:10] Hi, I'm Mohamed. My project asks whether optical flow can make a webcam look-away detector both faster and more reliable.",
 "The story of this project in five steps": "[0:10 to 0:45] Here is the whole talk in five steps. A detector that judges each webcam frame on its own flickers, and smoothing it makes it late. My idea was to let head motion, measured with Lucas-Kanade optical flow, decide how fast to react. In experiment one, with the original classifier, that fusion did not beat plain smoothing. When I looked into why, the classifier turned out to be close to a coin flip on my webcam. So in experiment two I fine-tuned it: the score doubled, but motion gating still added nothing. The footer shows which part of the report each slide covers.",
 "Why: attention alerts must be timely and trustworthy": "[0:45 to 1:15] Why this matters. focusedAI is a study tool that flags when you stop paying attention. Deciding frame by frame gives 76 false alarms per minute. The deployed smoothing fixes that, but then misses 82 percent of real look-aways. A tool that nags for nothing gets switched off, and one that reacts late is useless. So the real problem is timing: when do you look away, and when do you come back?",
 "What: decide on screen or away, frame by frame": "[1:15 to 1:50] Formally: every frame, the method says on screen or away, and I compare its switches with transitions I labelled by hand. I judge three numbers: false switches per minute, missed transitions within one second, and latency. My hypothesis: real look-aways come with head motion, and flicker does not. So I measure head motion with optical flow and use it to decide how fast the decision may change, while keeping the classifier frozen.",
 "Related work: what has been done": "[1:50 to 2:25] Related work. Engagement recognition from faces gives one label per image or clip, not the moment attention changes. Gaze and head-pose estimators answer where you look, but need trained models. Optical flow is classic, and sparse Lucas-Kanade is cheap enough to run next to a classifier on a laptop. Two-stream networks showed that motion adds information beyond single frames. I use a much simpler, rule-based fusion, and event-based metrics.",
 "Measuring head motion with Lucas–Kanade optical flow": "[2:25 to 3:05] How I measure head motion. A Haar cascade finds the face. Inside it I pick Shi-Tomasi corners, points that are easy to track. Lucas-Kanade assumes each point keeps its brightness and solves for its motion by least squares, with an image pyramid for large moves. A forward-backward check drops bad tracks. The median motion divided by the face width gives one number per frame that does not depend on the distance to the camera. I also record whether the face disappeared. All of this takes about four milliseconds per frame.",
 "Three ways to decide": "[3:05 to 3:45] Three ways to decide. The baseline averages the classifier's probability over time and switches with two thresholds. My proposed fusion, FlowGated, is the same filter, but it reacts fast while the head moves and smooths hard while it is still. FlowReturn ignores the classifier: a quick head movement means away, and moving back the way you came means back. Every method gets the same grid search.",
 "Experiment 1: the fusion does not beat smoothing": "[3:45 to 4:30] Experiment one: twelve webcam clips, nine and a half minutes, 130 transitions I placed by hand, with four-fold cross-validation, so every clip is scored by settings that never saw it. The raw classifier flickers 76 times a minute. The baseline misses 75 percent. FlowGated is not significantly better than the baseline on any metric. Motion alone, FlowReturn, has the best F1 and reacts fastest, although against the baseline that difference is not significant either. Adding head rotation did not help.",
 "Why? A near-chance classifier and small head turns": "[4:30 to 5:10] Why didn't the fusion work? Look at the middle panel: during the shaded look-aways, the classifier's probability barely moves. Its AUC on my webcam is 0.63, close to a coin flip. The gate opens when the head moves, but there is no evidence to let through. And motion alone has limits too: a threshold that catches 77 percent of head turns also fires 19 times a minute while I am just working, and eye-only glances barely move the head.",
 "Experiment 2: a better classifier doubles the score": "[5:10 to 5:55] So I tested that explanation. I fine-tuned the classifier on my own clips with the same folds, so each clip is scored by a model that never saw it. That took about twenty seconds per fold on a GPU. AUC went from 0.63 to 0.93, and plain smoothing more than doubled its score, from 0.28 to 0.64. So the classifier was the bottleneck. But motion still did not help: once tuned, the gate stays mostly closed, and even the simplest OR-fusion gave no significant gain. One caveat: this is one person.",
 "Conclusions and discussion": "[5:55 to 6:45] To conclude. Optical flow works: it tracks the face in almost every frame at four milliseconds, and with the weak classifier, motion alone was the best signal. But gating the classifier with motion did not beat plain smoothing, with either classifier. The real bottleneck was the classifier itself. Next steps: train on many people and test on new ones, track the iris for eye-only glances, and try a learned fusion instead of hand-made rules.",
 "THANKS": "[6:45 to 7:00] Thank you. The demo is online, and you can switch between the original and the fine-tuned classifier. I'm happy to take questions."
};
function slide(title, section, notes) {
  if (SCRIPT[title]) notes = SCRIPT[title];
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (RUBRIC.includes(section)) progress(s, section);
  if (notes) s.addNotes(notes);
  return s;
}
function txt(s, text, o) {
  s.addText(text, Object.assign({ isTextBox: true, fontSize: 16, color: C.text1, valign: "top", margin: 0 }, o));
}
function card(s, x, y, w, h, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 },
    line: { color: C.background2 }, objectName: name });
}
function bullets(items, o = {}) {
  return items.map((t, i) => ({ text: t, options: Object.assign({ bullet: true, breakLine: i < items.length - 1,
    paraSpaceAfter: 8 }, o) }));
}

// ---------------------------------------------------------------- 1 title
pres.addSection({ title: "Introduction" });
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
  s.addText("Using Optical Flow to Improve Webcam Look-Away Detection", { placeholder: "title" });
  s.addText([
    { text: "Mohamed Hiba", options: { bold: true, breakLine: true } },
    { text: "Computer Vision, Final Project", options: { breakLine: true } },
    { text: "December 2026" },
  ], { placeholder: "body" });
  s.addImage({ path: A("tracking.png"), x: 7.9, y: 1.3, w: 4.8, h: 4.8, objectName: "tracking-photo",
    altText: "Webcam frame with the detected face box and the tracked facial feature points" });
  txt(s, "Facial feature points tracked with Lucas–Kanade optical flow", { x: 7.9, y: 6.2, w: 4.8, h: 0.4,
    fontSize: 12, color: C.accent5 });
  s.addNotes(SCRIPT.TITLE);
}

// ---------------------------------------------------------------- 1b the story
{
  const s = slide("The story of this project in five steps", "Introduction",
    "Here is the whole talk in one slide. A webcam attention detector flickers, and smoothing makes it late. " +
    "My idea was to let head motion, measured with optical flow, decide how fast the detector reacts. " +
    "Experiment one, with the original frozen classifier: the fusion did not beat plain smoothing, and motion alone " +
    "was the best signal. So I investigated why, and found the classifier is close to a coin flip on my webcam. " +
    "Experiment two: I fine-tuned it on my clips, and the score doubled, but motion gating still added nothing. " +
    "The footer on every slide shows which of the five report sections we are in.");
  const steps = [
    ["Problem", "A per-frame detector flickers; smoothing makes it late", C.text2],
    ["Idea", "Let head motion (optical flow) decide how fast to react", C.accent1],
    ["Experiment 1", "Frozen classifier: the fusion does not beat smoothing; motion alone is best", C.accent2],
    ["Why?", "The classifier is near chance on my webcam (AUC 0.63)", C.accent4],
    ["Experiment 2", "Fine-tune it: score doubles (F1 0.28 → 0.64), but the motion gate still adds nothing", C.accent3],
  ];
  const cw = (W - 2 * M - 4 * 0.25) / 5;
  steps.forEach(([head, body, col], i) => {
    const x = M + i * (cw + 0.25);
    card(s, x, 1.7, cw, 3.6, "story-" + i);
    txt(s, String(i + 1), { x: x + 0.25, y: 1.9, w: 1.0, h: 0.8, fontSize: 40, bold: true, color: col });
    txt(s, head, { x: x + 0.25, y: 2.75, w: cw - 0.5, h: 0.5, fontSize: 19, bold: true, color: col });
    txt(s, body, { x: x + 0.25, y: 3.3, w: cw - 0.5, h: 1.9, fontSize: 15 });
    if (i < 4) s.addShape(pres.shapes.LINE, { x: x + cw + 0.02, y: 3.5, w: 0.21, h: 0,
      line: { color: C.accent5, width: 1.5, endArrowType: "triangle" } });
  });
  card(s, M, 5.6, W - 2 * M, 0.95, "story-answer");
  txt(s, [{ text: "Answer: ", options: { bold: true, color: C.text2 } },
    { text: "optical flow is a cheap, reliable motion signal, but the real bottleneck was the classifier, and once it works, simple smoothing is enough." }],
  { x: M + 0.3, y: 5.6, w: W - 2 * M - 0.6, h: 0.95, valign: "middle", fontSize: 17 });
}

// ---------------------------------------------------------------- 2 why
pres.addSection({ title: "Problem statement" });
{
  const s = slide("Why: attention alerts must be timely and trustworthy", "Problem statement",
    "focusedAI is a study tool that watches the webcam and flags when you stop paying attention. Its classifier " +
    "looks at one frame at a time, so on its own it flickers: 76 false switches per minute on my clips. The " +
    "deployed smoothing fixes the flicker but then misses most real look-aways. Users switch off a tool that " +
    "nags them for nothing, and a tool that reacts late or never is useless. So the real problem is the timing.");
  txt(s, bullets([
    "focusedAI classifies each webcam frame as focused, neutral or distracted (frozen MobileNetV3-Small)",
    "Frame by frame it flickers; smoothing removes flicker but delays or hides real look-aways",
    "A study tool that nags for nothing gets switched off; one that reacts late is useless",
  ], { paraSpaceAfter: 16 }), { x: M, y: 1.7, w: 6.0, h: 3.6, fontSize: 20 });
  const stat = (x, big, small, col, name) => {
    card(s, x, 1.7, 2.75, 2.6, name);
    txt(s, big, { x: x + 0.25, y: 1.95, w: 2.3, h: 1.1, fontSize: 54, bold: true, color: col });
    txt(s, small, { x: x + 0.25, y: 3.1, w: 2.3, h: 1.1, fontSize: 14, color: C.text1 });
  };
  stat(7.0, "76", "false switches per minute when the classifier decides on every frame", C.accent4, "stat-flicker");
  stat(10.0, "82%", "of real look-aways missed by the deployed smoothing", C.accent2, "stat-missed");
  txt(s, "The problem is temporal: when does the user look away, and when do they come back?",
    { x: M, y: 5.6, w: W - 2 * M, h: 0.6, fontSize: 20, bold: true, color: C.text2 });
}

// ---------------------------------------------------------------- 3 what
{
  const s = slide("What: decide on screen or away, frame by frame", "Problem statement",
    "Formally: every frame the method outputs on screen or away. I compare the moments it switches with " +
    "hand-labelled transitions. Three numbers: false switches per minute, missed transitions, and latency, " +
    "how long after the real transition the method reacts. The hypothesis: real look-aways come with head " +
    "motion, flicker does not. So I measure head motion with optical flow and keep the classifier frozen.");
  // timeline diagram
  const x0 = 1.9, x1 = 8.2, yT = 1.9, yP = 2.75, h = 0.45;
  txt(s, "truth", { x: M, y: yT + 0.05, w: 1.2, h: 0.4, fontSize: 14, color: C.accent5 });
  txt(s, "method", { x: M, y: yP + 0.05, w: 1.2, h: 0.4, fontSize: 14, color: C.accent5 });
  for (const y of [yT, yP]) s.addShape(pres.shapes.RECTANGLE, { x: x0, y, w: x1 - x0, h, fill: { color: C.background2 },
    line: { color: C.background2 } });
  const away = (y, a, b, col) => s.addShape(pres.shapes.RECTANGLE, { x: a, y, w: b - a, h, fill: { color: col },
    line: { color: col } });
  away(yT, 2.6, 4.0, C.text2); away(yT, 6.3, 7.4, C.text2);
  away(yP, 2.95, 4.15, C.accent1); away(yP, 5.0, 5.25, C.accent1);
  const lab = (x, y, t, col) => txt(s, t, { x, y, w: 1.9, h: 0.5, fontSize: 13, color: col, align: "center" });
  lab(2.0, 3.3, "latency", C.text1);
  lab(4.15, 3.3, "false switch", C.accent4);
  lab(5.9, 3.3, "missed transition", C.accent4);
  s.addShape(pres.shapes.LINE, { x: 2.6, y: 3.3, w: 0.35, h: 0, line: { color: C.text1, width: 1.5, endArrowType: "triangle" } });
  // metric list
  txt(s, [
    { text: "Judged by three numbers", options: { bold: true, color: C.text2, breakLine: true, fontSize: 18 } },
    ...bullets(["False switches per minute", "Missed transitions (±1 s tolerance)", "Response latency"]),
  ], { x: 8.9, y: 1.8, w: 3.9, h: 2.2, fontSize: 16 });
  card(s, M, 4.45, W - 2 * M, 1.6, "hypothesis");
  txt(s, [
    { text: "Hypothesis", options: { bold: true, color: C.text2, breakLine: true, fontSize: 20 } },
    { text: "Real look-aways come with visible head motion; classifier flicker does not. Measure head motion " +
      "with optical flow and use it to decide how fast the decision may change, keeping the classifier frozen." },
  ], { x: M + 0.35, y: 4.7, w: W - 2 * M - 0.7, h: 1.5, fontSize: 17 });
}

// ---------------------------------------------------------------- 4 related work
pres.addSection({ title: "Related work" });
{
  const s = slide("Related work: what has been done", "Related work",
    "Four lines of work. Engagement recognition from faces works, but gives one label per image or clip, not " +
    "the moment attention changes. Gaze and head-pose estimation answer where you look, but need trained " +
    "models. Optical flow is classic; sparse Lucas-Kanade is the cheap option that fits next to a classifier " +
    "on a laptop. And two-stream networks showed motion adds information beyond single frames; I use a much " +
    "simpler rule-based fusion, and event-based metrics as recommended by Ward et al.");
  const cells = [
    ["Engagement from webcams", "Whitehill et al. 2014; DAiSEE (Gupta et al. 2016); Kaur et al. 2018",
      "One label per image or clip. We need the moment attention changes."],
    ["Gaze and head pose", "MPIIGaze (Zhang et al. 2015); GazeCapture (Krafka et al. 2016); OpenFace 2.0 (2018); survey: Murphy-Chutorian & Trivedi 2009",
      "Need trained gaze or landmark models. We test a model-free motion signal."],
    ["Optical flow and tracking", "Lucas & Kanade 1981; Shi & Tomasi 1994; pyramidal LK (Bouguet 2001); FB error (Kalal et al. 2010); RAFT 2020",
      "Sparse pyramidal LK: about 4 ms per frame on a laptop CPU."],
    ["Fusion and evaluation", "Two-stream networks (Simonyan & Zisserman 2014); Kalman filter 1960; event metrics (Ward et al. 2011)",
      "Rule-based late fusion that gates smoothing; event-based metrics."],
  ];
  const cw = (W - 2 * M - 0.4) / 2, ch = 2.35;
  cells.forEach(([head, refs, diff], i) => {
    const x = M + (i % 2) * (cw + 0.4), y = 1.65 + Math.floor(i / 2) * (ch + 0.3);
    card(s, x, y, cw, ch, "related-" + i);
    txt(s, [
      { text: head, options: { bold: true, fontSize: 21, color: C.text2, breakLine: true, paraSpaceAfter: 8 } },
      { text: refs, options: { fontSize: 15, color: C.text1, breakLine: true, paraSpaceAfter: 10 } },
      { text: diff, options: { fontSize: 16, italic: true, color: C.accent1 } },
    ], { x: x + 0.3, y: y + 0.25, w: cw - 0.6, h: ch - 0.45 });
  });
}

pres.addSection({ title: "Proposed approach" });
// ---------------------------------------------------------------- 6 flow features
{
  const s = slide("Measuring head motion with Lucas–Kanade optical flow", "Proposed approach",
    "How the motion branch works. Haar cascade finds the face. Inside it I pick Shi-Tomasi corners, the " +
    "points that are easy to track. Lucas-Kanade assumes brightness constancy and a common motion in a small " +
    "window and solves for it by least squares; the pyramid handles larger motion. The forward-backward check " +
    "drops points that don't track back to where they started. From the surviving points: median motion " +
    "divided by face width, whether the face disappeared, and the rotation of an affine fit. About 4 ms per frame.");
  s.addImage({ path: A("tracking.png"), x: M, y: 1.6, w: 4.6, h: 4.6, objectName: "tracking-frame",
    altText: "Face box and tracked Shi-Tomasi corners on a webcam frame" });
  txt(s, "Face box (Haar cascade) and tracked Shi–Tomasi corners", { x: M, y: 6.3, w: 4.6, h: 0.4, fontSize: 12,
    color: C.accent5 });
  txt(s, [
    { text: "Optical flow constraint", options: { bold: true, color: C.text2, fontSize: 19, breakLine: true } },
    { text: "I" }, { text: "x", options: { subscript: true } }, { text: " u + I" }, { text: "y", options: { subscript: true } },
    { text: " v + I" }, { text: "t", options: { subscript: true } },
    { text: " = 0, solved by least squares in a 21×21 window, 3 pyramid levels; " +
      "points failing a forward–backward check (> 1 px) are dropped", options: { breakLine: true, paraSpaceAfter: 14 } },
    { text: "Features per frame", options: { bold: true, color: C.text2, fontSize: 19, breakLine: true } },
    ...bullets([
      "Motion: median point displacement ÷ face width (independent of distance to the camera)",
      "Face lost: no frontal face detected (head turned far away)",
      "Rotation: affine fit to the points (RANSAC); the face narrows when the head turns",
    ]),
  ], { x: 5.8, y: 1.6, w: 6.9, h: 4.0, fontSize: 16 });
  card(s, 5.8, 5.7, 6.9, 0.9, "runtime");
  txt(s, [{ text: "≈ 4 ms per frame ", options: { bold: true, color: C.accent1 } },
    { text: "on a laptop CPU, next to 2 ms for the classifier" }],
  { x: 6.1, y: 5.7, w: 6.4, h: 0.9, valign: "middle", fontSize: 17 });
}

// ---------------------------------------------------------------- 7 policies
{
  const s = slide("Three ways to decide", "Proposed approach",
    "The three methods that matter. The baseline is EMA plus hysteresis on the classifier: average over time, " +
    "switch above one threshold, switch back below a lower one. FlowGated, my proposed fusion, is the same " +
    "filter, but fast while the head moves and slow while it is still. FlowReturn ignores the classifier: a " +
    "quick head movement means away, moving back the way you came means back. I also ran the raw classifier, " +
    "the original demo logic, a simpler flow-only rule, and FlowReturn with rotation. All parameters are tuned " +
    "the same way.");
  const cols = [
    ["Baseline", "EMA + hysteresis", "classifier only", C.accent2,
      ["Average p(away) over time", "Switch above 0.5, back below 0.4", "Fixed smoothing: fewer false alarms means more delay"]],
    ["Proposed fusion", "FlowGated", "classifier + motion", C.accent3,
      ["Same filter, speed set by head motion", "Head moving: react fast", "Head still: smooth hard, ignore flicker"]],
    ["Motion only", "FlowReturn", "no classifier", C.accent4,
      ["Quick head movement: away", "Head moves back the way it came: back", "Face lost: away until it returns"]],
  ];
  const cw = (W - 2 * M - 0.8) / 3;
  cols.forEach(([kind, name, uses, col, items], i) => {
    const x = M + i * (cw + 0.4);
    card(s, x, 1.65, cw, 3.9, "policy-" + i);
    txt(s, kind.toUpperCase(), { x: x + 0.3, y: 1.9, w: cw - 0.6, h: 0.35, fontSize: 13, bold: true, color: C.accent5 });
    txt(s, name, { x: x + 0.3, y: 2.25, w: cw - 0.6, h: 0.6, fontSize: 26, bold: true, color: col });
    txt(s, uses, { x: x + 0.3, y: 2.85, w: cw - 0.6, h: 0.4, fontSize: 15, italic: true, color: C.text2 });
    txt(s, bullets(items), { x: x + 0.3, y: 3.45, w: cw - 0.6, h: 2.3, fontSize: 16 });
  });
  txt(s, "Also compared: raw classifier, the original demo logic (as deployed and tuned), a simpler flow-only rule, and FlowReturn + rotation.",
    { x: M, y: 6.15, w: W - 2 * M, h: 0.5, fontSize: 14, color: C.accent5 });
}

pres.addSection({ title: "Results and analysis" });
// ---------------------------------------------------------------- 9 results table
{
  const s = slide("Experiment 1: the fusion does not beat smoothing", "Results and analysis",
    "Held-out results. The raw classifier switches 76 times a minute. The deployed demo misses 82 percent. " +
    "EMA with hysteresis is the baseline. FlowGated, the fusion, is not significantly better than the baseline " +
    "on any metric. The two motion-only methods have the best event F1, and FlowReturn reacts in 0.04 seconds, " +
    "0.15 seconds faster than the simpler flow rule, which is statistically significant. Adding rotation did not help.");
  const hdr = ["Method", "Uses", "False switches / min", "Missed", "Event F1", "Median latency"];
  const rows = [
    ["Raw classifier", "classifier", "75.8", "34%", "0.18", "0.04 s"],
    ["Demo (as deployed)", "classifier", "7.8", "82%", "0.21", "0.30 s"],
    ["EMA + hysteresis", "classifier", "6.8", "75%", "0.28", "0.17 s"],
    ["Flow only", "motion", "9.0", "69%", "0.31", "0.17 s"],
    ["FlowReturn", "motion", "9.9", "68%", "0.32", "0.04 s"],
    ["FlowReturn + rotation", "motion", "12.4", "68%", "0.29", "0.05 s"],
    ["FlowGated (fusion)", "both", "11.5", "72%", "0.26", "0.16 s"],
  ];
  const head = hdr.map((t, j) => ({ text: t, options: { bold: true, color: HEX.dk2, fill: { color: HEX.lt2 },
    align: j < 2 ? "left" : "right" } }));
  const body = rows.map((r) => r.map((t, j) => ({ text: t, options: {
    bold: r[0] === "FlowReturn", color: r[0] === "FlowReturn" ? HEX.accent4 : HEX.dk1,
    fill: { color: r[0] === "FlowReturn" ? "FBEFE4" : "FFFFFF" }, align: j < 2 ? "left" : "right" } })));
  s.addTable([head, ...body], { x: M, y: 1.6, w: 8.1, colW: [2.35, 1.15, 1.5, 0.95, 1.0, 1.15], fontSize: 14,
    rowH: 0.48, border: { type: "solid", pt: 0.75, color: "DDDDDD" }, margin: [0, 0.08, 0, 0.08], valign: "middle",
    objectName: "results-table" });
  txt(s, "12 webcam clips (9.5 min), 130 transitions labelled by hand; 4-fold cross-validation by clip. Lower is better except event F1.",
    { x: M, y: 5.6, w: 8.1, h: 0.6, fontSize: 13, color: C.accent5 });
  card(s, 9.1, 1.6, W - M - 9.1, 3.85, "results-takeaways");
  txt(s, [
    { text: "Takeaways", options: { bold: true, fontSize: 19, color: C.text2, breakLine: true, paraSpaceAfter: 8 } },
    ...bullets([
      "FlowGated vs. baseline: no significant difference on any metric",
      "Motion-only methods have the best event F1 (not significant vs. baseline)",
      "FlowReturn reacts 0.15 s faster than flow only (95% CI −0.28 to −0.02 s)",
      "Rotation from an affine fit did not help",
    ]),
  ], { x: 9.35, y: 1.85, w: W - M - 9.6, h: 3.5, fontSize: 15 });
}

// ---------------------------------------------------------------- 11 why
{
  const s = slide("Why? A near-chance classifier and small head turns", "Results and analysis",
    "Why did the fusion fail? Look at the middle panel: the classifier's probability of away hardly moves " +
    "during the real look-aways, shaded. Its AUC on my webcam is 0.63, close to a coin flip. Motion opens the " +
    "gate, but there is nothing to let through. And motion alone has a limit too: my head turns were small. A " +
    "threshold that catches 77 percent of turns also fires about 19 times a minute while I'm just working.");
  s.addImage({ path: A("timeline_s01_glasses_02.png"), x: M, y: 1.5, w: 7.6, h: 4.85, objectName: "timeline-figure",
    altText: "One clip: head motion, classifier probability with true away periods, and each method's decisions" });
  const stat = (y, big, small, name) => {
    card(s, 8.6, y, W - M - 8.6, 2.2, name);
    txt(s, big, { x: 8.85, y: y + 0.15, w: W - M - 9.1, h: 0.9, fontSize: 44, bold: true, color: C.accent4 });
    txt(s, small, { x: 8.85, y: y + 1.05, w: W - M - 9.1, h: 1.05, fontSize: 15 });
  };
  stat(1.5, "AUC 0.63", "Frozen classifier on this webcam (0.5 = coin flip): no evidence for the gate to pass", "stat-auc");
  stat(4.0, "18.6 / min", "On-screen motion bursts at a threshold that catches 77% of head turns", "stat-bursts");
}

// ---------------------------------------------------------------- 11b follow-up: fine-tuned classifier
{
  const s = slide("Experiment 2: a better classifier doubles the score", "Results and analysis",
    "To test my explanation I fine-tuned the classifier on my own clips, with the same four folds, so every " +
    "clip is scored by a model that never saw it. AUC went from 0.63 to 0.93, and plain smoothing more than doubled " +
    "its event F1, from 0.28 to 0.64. So the classifier really was the bottleneck. But even with a good classifier, " +
    "motion gating did not help: once tuned, the gate stays mostly closed and FlowGated becomes plain smoothing. " +
    "I also tried the simplest fusion, away if either the classifier or motion says so: 0.66, not a significant gain. " +
    "Caveat: this is one person, so it shows adaptation to me and my camera, not generalisation.");
  const stat = (x, big, small, name) => {
    card(s, x, 1.6, 3.0, 2.2, name);
    txt(s, big, { x: x + 0.25, y: 1.8, w: 2.6, h: 0.8, fontSize: 30, bold: true, color: C.accent3 });
    txt(s, small, { x: x + 0.25, y: 2.7, w: 2.6, h: 1.0, fontSize: 14 });
  };
  stat(M, "0.63 → 0.93", "Classifier AUC on held-out clips after fine-tuning", "stat-ft-auc");
  stat(M + 3.3, "0.28 → 0.64", "Event F1 of plain smoothing; misses 75% → 36%", "stat-ft-f1");
  const hdr = ["Fine-tuned classifier +", "FS / min", "Missed", "Event F1"];
  const rows = [
    ["EMA + hysteresis", "5.0", "36%", "0.64"],
    ["FlowGated, original grid", "9.0", "43%", "0.51"],
    ["FlowGated, wider grid", "5.2", "35%", "0.64"],
    ["EMA OR FlowReturn", "4.0", "37%", "0.66"],
    ["FlowReturn (no classifier)", "9.9", "68%", "0.32"],
  ];
  const head = hdr.map((t, j) => ({ text: t, options: { bold: true, color: HEX.dk2, fill: { color: HEX.lt2 },
    align: j < 1 ? "left" : "right" } }));
  const body = rows.map((r) => r.map((t, j) => ({ text: t, options: { color: HEX.dk1, fill: { color: "FFFFFF" },
    align: j < 1 ? "left" : "right" } })));
  s.addTable([head, ...body], { x: M, y: 4.05, w: 6.3, colW: [2.9, 1.3, 0.95, 1.15], fontSize: 14, rowH: 0.4,
    border: { type: "solid", pt: 0.75, color: "DDDDDD" }, margin: [0, 0.08, 0, 0.08], valign: "middle",
    objectName: "ft-table" });
  card(s, 7.4, 1.6, W - M - 7.4, 4.75, "ft-takeaways");
  txt(s, [
    { text: "What it shows", options: { bold: true, fontSize: 19, color: C.text2, breakLine: true, paraSpaceAfter: 8 } },
    ...bullets([
      "Same 4 clip folds: each clip scored by a model that never saw it (about 20 s per fold on a GPU)",
      "The classifier was the bottleneck",
      "Even with a good classifier, motion gating adds nothing: tuned, the gate stays mostly closed",
      "Original FlowGated grid: significantly worse (F1 −0.13, CI −0.22 to −0.04)",
      "Late fusion (away if either says so): F1 0.66, not significant (CI −0.02 to +0.06)",
      "One subject: adaptation to me and my camera, not generalisation",
    ]),
  ], { x: 7.65, y: 1.85, w: W - M - 7.9, h: 4.4, fontSize: 15 });
}

// ---------------------------------------------------------------- 12 conclusions
pres.addSection({ title: "Conclusions" });
{
  const s = slide("Conclusions and discussion", "Conclusions",
    "To conclude. The optical flow branch works: it tracks the face in almost every frame at 4 milliseconds, " +
    "it catches phone glances, and motion alone beat the frozen classifier. The proposed fusion did not " +
    "beat plain smoothing, because the frozen classifier doesn't transfer to my webcam; fine-tuning it fixed that, " +
    "but the gate still added nothing. Next: more people in the training data, iris tracking for eye-only " +
    "glances, a learned fusion of motion and classifier, and proper head-pose angles.");
  const cols = [
    ["What worked", C.accent3, ["Face found in 98% of frames; flow valid in over 99%, at about 4 ms per frame", "Phone glances stand out clearly in head motion",
      "Fine-tuning the classifier: AUC 0.63 → 0.93, F1 0.28 → 0.64"]],
    ["What did not", C.accent4, ["FlowGated not better than plain smoothing, with either classifier", "Frozen classifier near chance (AUC 0.63)",
      "Eye-only glances: still 45% missed"]],
    ["Next steps", C.accent2, ["Train on many people, test on unseen ones", "Iris tracking for eye-only glances",
      "Learned fusion (small GRU) and head-pose angles"]],
  ];
  const cw = (W - 2 * M - 0.8) / 3;
  cols.forEach(([head, col, items], i) => {
    const x = M + i * (cw + 0.4);
    card(s, x, 1.65, cw, 3.3, "concl-" + i);
    txt(s, head, { x: x + 0.3, y: 1.9, w: cw - 0.6, h: 0.6, fontSize: 22, bold: true, color: col });
    txt(s, bullets(items), { x: x + 0.3, y: 2.6, w: cw - 0.6, h: 2.8, fontSize: 16 });
  });
  txt(s, "Answer: optical flow is a cheap, useful signal, but the bottleneck was the classifier; once it works, simple smoothing is enough and motion gating adds nothing.",
    { x: M, y: 5.35, w: W - 2 * M, h: 0.8, fontSize: 19, bold: true, color: C.text2 });
}

// ---------------------------------------------------------------- 13 thanks
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Conclusions" });
  s.addText("Thank you. Questions?", { placeholder: "title" });
  s.addText([
    { text: "Live demo", options: { bold: true, breakLine: true } },
    { text: "huggingface.co/spaces/Mohamedhiba/focusedAI-demo", options: { fontSize: 15, hyperlink: { url: "https://huggingface.co/spaces/Mohamedhiba/focusedAI-demo" }, breakLine: true, paraSpaceAfter: 12 } },
    { text: "Code and report", options: { bold: true, breakLine: true } },
    { text: "github.com/mohamedhiba/focusedAI", options: { fontSize: 15, hyperlink: { url: "https://github.com/mohamedhiba/focusedAI" } } },
  ], { placeholder: "body" });
  s.addImage({ path: A("tracking.png"), x: 7.9, y: 1.3, w: 4.8, h: 4.8, objectName: "tracking-photo-end",
    altText: "Webcam frame with tracked facial feature points" });
  s.addNotes(SCRIPT.THANKS);
}

// ---------------------------------------------------------------- backup: trade-off
pres.addSection({ title: "Backup" });
{
  const s = slide("Backup: trade-off between false alarms and delay", "Backup",
    "Each curve sweeps one knob: more smoothing goes right and down. Lower-left is better. FlowGated's points " +
    "sit on the EMA curve, so motion gating did not move the trade-off. FlowReturn's curve is to the left: " +
    "about five false switches per minute at 0.08 seconds, where EMA needs 0.24 seconds for a similar rate.");
  s.addImage({ path: A("tradeoff.png"), x: M, y: 1.5, w: 7.3, h: 5.05, objectName: "tradeoff-figure",
    altText: "False switches per minute against median latency for four methods as each method's knob is swept" });
  txt(s, [
    { text: "Lower-left is better", options: { bold: true, fontSize: 19, color: C.text2, breakLine: true, paraSpaceAfter: 12 } },
    ...bullets([
      "FlowGated (green) sits on the EMA curve (blue): gating did not move the trade-off",
      "FlowReturn (red) lies to the left: about 5 false switches per minute at 0.08 s, where EMA needs 0.24 s",
      "Curves use settings tuned on all clips: they show shape, not held-out scores",
    ]),
  ], { x: 8.3, y: 1.8, w: W - M - 8.3, h: 4.5, fontSize: 16 });
}

// ---------------------------------------------------------------- 5 pipeline
{
  const s = slide("Backup: system pipeline", "Backup",
    "The pipeline. Each webcam frame goes two ways. The existing frozen classifier gives the probability of " +
    "looking away. The new branch finds the face, tracks corner points on it with pyramidal Lucas-Kanade, and " +
    "summarises head motion. A decision policy combines them. Only the policy differs between the methods I " +
    "compare, so any difference comes from how motion is used.");
  const box = (x, y, w, h, t, fill, name, col) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill },
      line: { color: fill }, objectName: name });
    txt(s, t, { x: x + 0.15, y, w: w - 0.3, h, fontSize: 16, align: "center", valign: "middle", color: col || C.text1 });
  };
  const arrow = (x, y, w, h) => s.addShape(pres.shapes.LINE, { x, y, w, h, line: { color: C.accent5, width: 1.75,
    endArrowType: "triangle" } });
  box(M, 3.05, 1.9, 1.2, "Webcam frame", C.background2, "pipe-frame");
  box(3.1, 1.75, 3.5, 1.3, [{ text: "Frozen MobileNetV3-Small", options: { bold: true, breakLine: true } },
    { text: "p(away) per frame" }], C.background2, "pipe-clf");
  box(3.1, 4.25, 3.5, 1.5, [{ text: "Face tracker + Lucas–Kanade", options: { bold: true, breakLine: true } },
    { text: "head motion, face lost, rotation" }], HEX.accent1, "pipe-flow", C.background1);
  box(7.4, 3.05, 2.6, 1.2, [{ text: "Decision policy", options: { bold: true, breakLine: true } },
    { text: "7 compared" }], C.text2, "pipe-policy", C.background1);
  box(10.8, 3.05, 1.9, 1.2, "On screen / away", C.background2, "pipe-out");
  arrow(2.5, 3.4, 0.6, -0.95); arrow(2.5, 3.9, 0.6, 1.0);
  arrow(6.6, 2.4, 0.8, 0.95); arrow(6.6, 5.0, 0.8, -1.05); arrow(10.0, 3.65, 0.8, 0);
  txt(s, "New in this project: the orange branch and the motion-based policies. The classifier is never retrained.",
    { x: M, y: 6.25, w: W - 2 * M, h: 0.5, fontSize: 16, color: C.accent5 });
}

// ---------------------------------------------------------------- 8 setup
{
  const s = slide("Backup: data and evaluation setup", "Backup",
    "Data. I recorded twelve clips with a voice that told me when to look away: head turns, looking at my " +
    "phone, eye-only glances, plus distractors like nodding or touching my face while still looking at the " +
    "screen. Two clips have no cues at all. I then placed all 130 transitions on their exact frame by hand, " +
    "because the cue times are about 1.7 seconds early. Everything is tuned with 4-fold cross-validation, so " +
    "each clip is scored by settings that never saw it.");
  const stats = [["12", "clips (10 cued, 2 natural)"], ["9.5", "minutes of webcam video"],
    ["130", "transitions placed by hand"], ["4-fold", "cross-validation by clip"]];
  const sw = (W - 2 * M - 0.9) / 4;
  stats.forEach(([big, small], i) => {
    const x = M + i * (sw + 0.3);
    card(s, x, 1.65, sw, 1.9, "setup-stat-" + i);
    txt(s, big, { x: x + 0.25, y: 1.8, w: sw - 0.5, h: 0.9, fontSize: 44, bold: true, color: C.accent1 });
    txt(s, small, { x: x + 0.25, y: 2.75, w: sw - 0.5, h: 0.7, fontSize: 15 });
  });
  txt(s, bullets([
    "A spoken cue tells the subject when to look away: head turns, phone, eye-only glances",
    "Distractors that are not look-aways: nodding, leaning back, touching the face, stretching",
    "Labels never derived from the flow signal; detections count if within ±1 s of the labelled frame",
    "Every method gets the same grid search for event F1; 95% bootstrap confidence intervals over clips",
  ]), { x: M, y: 3.95, w: W - 2 * M, h: 2.6, fontSize: 17 });
}

pres.writeFile({ fileName: OUT }).then(async () => {
  await applyTheme(OUT, THEME);
  console.log("wrote " + OUT);
});
