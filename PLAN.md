# Optical Flow for Webcam Look-Away Detection — Project Plan

Computer Vision course project (individual). Builds on focusedAI.

## Goal

Test whether Lucas–Kanade optical flow on facial features (visible head motion)
helps a **fixed** webcam classifier detect when someone looks away from the
screen or returns to it, compared with the existing smoothing logic.

## Constraints / decisions

- **Classifier stays fixed.** `engage_v2/best.pt` (MobileNetV3-Small) is downloaded
  from Hugging Face and never retrained or fine-tuned. Improvements must come from
  the temporal / motion logic, so the comparison is fair.
- **Late fusion, no learned model.** Flow and classifier outputs are combined by
  rules with a handful of thresholds. Training on our own clips is out of scope.
- **Binary target:** `on-screen` vs `away`.
  Classifier mapping: `distracted` → away; `focused`, `neutral` → on-screen.
- The classifier likely overfit its original dataset (small, low variation).
  Acknowledged and out of scope; the project measures what temporal logic adds.

## Methods compared

| Method | Description |
|---|---|
| `RawArgmax` | Per-frame classifier decision, no smoothing (lower bound) |
| `EmaHysteresis` | Existing demo logic (EMA + hysteresis + neutral tie-break) — **baseline** |
| `FlowOnly` | Lucas–Kanade motion features + thresholds, no classifier (ablation) |
| `FlowGated` | **Proposed:** classifier probabilities with motion-gated smoothing |

`FlowGated` behavior:
- Head still → heavy smoothing / large switch margin (suppress classifier flicker).
- Large head motion → reset EMA, lower the hysteresis margin (respond to real turns fast).
- Face lost, or large cumulative displacement from the last stable on-screen pose
  → direct evidence for `away`.

Optional extra if time permits: logistic regression on ~5 features
(classifier p(away), motion magnitude, cumulative displacement, face-lost,
tracked-point fraction) with leave-one-clip-out evaluation.

## Metrics

Event-based, with a matching tolerance window (e.g. ±1 s):
- **False switches** — predicted transitions with no matching labeled transition (count and per minute)
- **Missed transitions** — labeled transitions with no matching prediction
- **Response latency** — labeled → matched predicted transition (median, p90)
- Secondary: frame accuracy, per-frame runtime overhead of the flow step

Thresholds are tuned on dev clips; results reported on held-out test clips.
The baseline gets the same tuning budget. Each method also gets a tradeoff curve
(false switches vs latency) over its main parameter.

## Phases

- [x] **0. Setup** — Python 3.13 venv, weights from HF, demo runs, `cv` branch
- [x] **1. Refactor** — split `demo/app.py` into
  - `focusedai/frame_model.py`: frame → calibrated probabilities (temp, bias, preproc)
  - `focusedai/policies.py`: probability stream → label (`RawArgmax`, `EmaHysteresis`)
  - demo uses the same modules
- [ ] **2. Data** — *tools done (recorder with spoken cues, annotator); recording pending* — `scripts/record_clips.py` (30 fps, per-frame timestamps),
  `scripts/annotate.py` (key presses mark away-start / back-on-screen → `clips/<id>.json`).
  ~20 clips × 30–60 s, ~5 look-aways each. Vary lighting, glasses, slow/fast turns,
  looking down at phone, eye-only glances. Include no-look-away hard negatives
  (nodding, leaning, touching face, people in background).
- [x] **3. Optical flow** — `focusedai/flow.py`: Haar face detection →
  `goodFeaturesToTrack` in the face box → `calcOpticalFlowPyrLK` with forward-backward
  check → re-detect every N frames or when points drop. Per-frame features:
  median (dx, dy) / face width, magnitude, cumulative displacement, tracked fraction,
  face-lost flag. Implement `FlowOnly` and `FlowGated`.
- [x] **4. Evaluation** (pipeline done; 4-fold CV by clip, bootstrap CIs; awaiting real clips) — `scripts/run_eval.py`: cache per-frame classifier outputs and
  flow features once, run all policies offline, compute metrics, dev/test split, grid search.
- [ ] **5. Write-up & demo** — *report draft + live demo done; discussion needs real results* — — results table, tradeoff curves, per-clip timeline plots,
  failure cases, optional flow-vector overlay in the demo.

## Known risks / limitations

- Optical flow sees head motion, not eye motion → eye-only glances are an expected failure mode.
- The classifier may be weak on this webcam/person; check early in Phase 2.
- Single-subject data limits generalization; a second person is a nice-to-have.

## Environment

```bash
/opt/homebrew/bin/python3.13 -m venv .venv   # 3.11-3.13 work; 3.14 is too new for torch
.venv/bin/pip install -r requirements.txt matplotlib pandas
.venv/bin/python -c "from huggingface_hub import hf_hub_download as d; d('Mohamedhiba/focusedAI-engage-v2','best.pt',local_dir='weights')"
CKPT_PATH=weights/best.pt PYTHONPATH=$PWD .venv/bin/python app.py
```

Notes: Python 3.14 is too new for torch; OpenCV is pinned `<5` (v5 removed
`CascadeClassifier`); the demo supports both Gradio 4 (`mirror_webcam`) and
Gradio ≥5 (`webcam_options`).

## Decisions made during implementation

- Two smoothing baselines: the demo logic itself, and a binary EMA + Schmitt hysteresis (`EmaSchmitt`).
  FlowGated is EmaSchmitt plus motion gating, so that pair isolates what motion adds.
- Bug found in the demo: its hysteresis keeps a held label's old confidence, so once a label's
  confidence goes above 0.95 the output can never change. Reported as "Demo (as deployed)". The tuned
  baseline uses the fixed version (`fix_hold=True`).
- Tuning: exhaustive grid per method, same objective (event F1 at ±1 s, then latency, then false
  switches), 4-fold cross-validation by clip. Each clip is scored only by parameters tuned without it.
