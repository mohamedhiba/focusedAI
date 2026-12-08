# demo/flow_app.py — browser demo of the optical-flow look-away detector (Gradio, runs on HF Spaces).
#
# Streams the webcam, tracks facial feature points with pyramidal Lucas–Kanade, and shows four
# decisions side by side: the raw classifier, EMA + hysteresis, FlowGated and FlowReturn (motion only).
# The classifier can be the original frozen model or the one fine-tuned on the author's webcam clips.
#   python demo/flow_app.py               # local
import os
import sys
import time

import cv2
import gradio as gr
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusedai.flow import FaceFlowTracker, FlowConfig  # noqa: E402
from focusedai.frame_model import FrameClassifier  # noqa: E402
from focusedai.policies import AWAY, EmaSchmitt, FlowGated, FlowReturn, RawArgmax  # noqa: E402

# Parameters tuned on the 12 annotated clips (all-clip optimum): results/best_params.json for the
# frozen classifier, results_ft_wide/best_params.json for the fine-tuned one.
EMA_PARAMS = dict(s=0.5, hi=0.5, lo=0.4)
FLOWGATED_PARAMS = dict(s_slow=0.9, s_fast=0.5, hi=0.7, lo=0.3, mid_fast=0.5, tau_m=0.015, hold=8,
                        use_lost=True, use_disp=True, tau_disp=0.2)
EMA_PARAMS_FT = dict(s=0.8, hi=0.7, lo=0.4)
FLOWGATED_PARAMS_FT = dict(s_slow=0.8, s_fast=0.6, hi=0.7, lo=0.4, mid_fast=0.5, tau_m=0.04, hold=4,
                           use_lost=False, use_disp=False, tau_disp=0.2)
FROZEN, FINETUNED = "Original (frozen)", "Fine-tuned on the author's webcam"
FLOWRETURN_PARAMS = {'win': 10, 'tau_on': 0.12, 'ret_frac': 0.5, 'min_away': 10, 'lost_frames': 6, 'back_frames': 6}


def find_ckpt():
    path = os.getenv("CKPT_PATH", "weights/best.pt")
    if os.path.exists(path):
        return path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=os.getenv("HF_WEIGHTS_REPO", "Mohamedhiba/focusedAI-engage-v2"),
                           filename=os.getenv("HF_WEIGHTS_FILE", "best.pt"))


CLF = FrameClassifier(find_ckpt(), device="cpu")
AI = CLF.away_index


def find_ft_ckpt():
    path = os.getenv("FT_CKPT_PATH", "weights/finetuned_webcam.pt")
    if os.path.exists(path):
        return path
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=os.getenv("HF_WEIGHTS_REPO", "Mohamedhiba/focusedAI-engage-v2"),
                               filename="finetuned_webcam.pt")
    except Exception as e:  # demo still works with the original classifier only
        print("fine-tuned weights not available:", e)
        return None


FT_PATH = find_ft_ckpt()
# fine-tuned model: trained with plain softmax (no demo bias/temperature) on away vs on-screen only
CLF_FT = FrameClassifier(FT_PATH, device="cpu", temp=1.0, bias={}) if FT_PATH else None
FI = CLF.labels.index("focused")


def classify(rgb, mode):
    if mode == FINETUNED and CLF_FT is not None:
        p = CLF_FT(rgb)
        pa = p[AI] / max(p[AI] + p[FI], 1e-9)  # the model was trained on these two classes only
        q = np.zeros_like(p)
        q[AI], q[FI] = pa, 1.0 - pa
        return q
    return CLF(rgb)


class Session:
    def __init__(self, mode=FROZEN):
        self.mode = mode
        ft = mode == FINETUNED
        self.tracker = FaceFlowTracker(FlowConfig())
        self.pols = {
            "Raw classifier": RawArgmax(labels=CLF.labels),
            "EMA + hysteresis": EmaSchmitt(away_index=AI, **(EMA_PARAMS_FT if ft else EMA_PARAMS)),
            "FlowGated": FlowGated(away_index=AI, **(FLOWGATED_PARAMS_FT if ft else FLOWGATED_PARAMS)),
            "FlowReturn (motion only)": FlowReturn(**FLOWRETURN_PARAMS),
        }
        for p in self.pols.values():
            p.reset()
        self.mag = []
        self.t_last = None
        self.fps = 0.0


def process(rgb, mode, sess):
    if rgb is None:
        return None, "", sess
    if sess is None or sess.mode != mode:
        sess = Session(mode)
    rgb = np.ascontiguousarray(rgb)
    h0, w0 = rgb.shape[:2]
    if w0 > 640:
        rgb = cv2.resize(rgb, (640, int(h0 * 640 / w0)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    f = sess.tracker.update(gray)
    p = classify(rgb, mode)
    dec = {k: pol.step(p, f) for k, pol in sess.pols.items()}
    fg = sess.pols["FlowGated"]

    now = time.perf_counter()
    if sess.t_last is not None:
        sess.fps = 0.8 * sess.fps + 0.2 / max(now - sess.t_last, 1e-6)
    sess.t_last = now

    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    H, W = vis.shape[:2]
    tr = sess.tracker
    if tr.box is not None:
        x, y, w, h = tr.box
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0) if f["face"] else (0, 0, 255), 1)
    if tr.last_flow is not None:
        for (x0, y0), (x1, y1) in zip(*tr.last_flow):
            cv2.circle(vis, (int(x1), int(y1)), 2, (0, 165, 255), -1)
            cv2.line(vis, (int(x1), int(y1)), (int(x1 + 6 * (x1 - x0)), int(y1 + 6 * (y1 - y0))), (0, 165, 255), 1)
    sess.mag = (sess.mag + [f["mag"]])[-W:]
    cv2.rectangle(vis, (0, H - 60), (W, H), (0, 0, 0), -1)
    scale = 50.0 / (fg.tau_m * 3)
    base = H - 5
    for i in range(1, len(sess.mag)):
        cv2.line(vis, (i - 1, base - int(min(sess.mag[i - 1] * scale, 50))),
                 (i, base - int(min(sess.mag[i] * scale, 50))), (0, 165, 255), 1)
    ty = base - int(fg.tau_m * scale)
    cv2.line(vis, (0, ty), (W, ty), (150, 150, 150), 1)
    cv2.putText(vis, "head motion (grey line = gate threshold)", (6, H - 46), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (200, 200, 200), 1)
    out = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)

    rows = "".join(
        f"<div style='font-size:20px;margin:4px 0'><b>{k}:</b> "
        f"<span style='color:{'#e33' if d == AWAY else '#2a2'};font-weight:bold'>"
        f"{'AWAY' if d == AWAY else 'on screen'}</span></div>" for k, d in dec.items())
    info = (f"<div style='font-size:14px;color:#888;margin-top:8px'>p(away) = {p[AI]:.2f} &nbsp; "
            f"motion = {f['mag']:.3f} face widths/frame &nbsp; gate = {'OPEN' if fg.gate else 'closed'} &nbsp; "
            f"face = {'yes' if f['face'] else 'NO'} &nbsp; points = {int(f['npts'])} &nbsp; "
            f"{sess.fps:.1f} frames/s processed</div>")
    return out, rows + info, sess


DESC = """
# focusedAI: optical flow for webcam look-away detection
Allow the webcam and press **record**. Orange dots are facial feature points tracked with pyramidal
Lucas–Kanade optical flow; the bottom graph is head motion. Four decisions are shown side by side:
the **raw** frozen MobileNetV3 classifier, **EMA + hysteresis** smoothing, **FlowGated**, which
smooths lightly while the head moves and heavily while it is still, and **FlowReturn**, which uses head
motion only (a quick head movement = away, moving back the way you came = back).

Try: turn your head left/right, look down at a phone, glance with only your eyes, nod.
In the evaluation (12 hand-annotated clips) FlowGated was **not** significantly better than plain
smoothing: the frozen classifier barely separates away from on-screen frames on a new webcam (AUC 0.63).
Choose **Fine-tuned** to use the classifier adapted to the author's webcam clips (held-out AUC 0.93,
plain smoothing event F1 0.28 → 0.64). It was trained on one person, so it works best for that person
and setting.
The demo runs on a free CPU over the network, so the frame rate is lower than the 23 FPS the
parameters were tuned at, which also changes the motion scale.
[Code and report](https://github.com/mohamedhiba/focusedAI)
"""


def build():
    with gr.Blocks(title="focusedAI optical-flow demo") as demo:
        gr.Markdown(DESC)
        sess = gr.State(None)
        mode = gr.Radio([FINETUNED, FROZEN] if CLF_FT is not None else [FROZEN],
                        value=FINETUNED if CLF_FT is not None else FROZEN, label="Classifier")
        with gr.Row():
            cam_kwargs = dict(sources=["webcam"], streaming=True, type="numpy", label="Webcam")
            if hasattr(gr, "WebcamOptions"):
                cam_kwargs["webcam_options"] = gr.WebcamOptions(mirror=True)
            else:
                cam_kwargs["mirror_webcam"] = True
            cam = gr.Image(**cam_kwargs)
            with gr.Column():
                vis = gr.Image(label="Tracking", type="numpy")
                out = gr.HTML()
        cam.stream(process, inputs=[cam, mode, sess], outputs=[vis, out, sess], stream_every=0.1,
                   concurrency_limit=4)
    return demo


if __name__ == "__main__":
    build().launch()
