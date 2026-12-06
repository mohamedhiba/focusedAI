# scripts/live.py — live webcam view: tracked face points, flow arrows, motion meter, and the
# decisions of the baseline (EMA + hysteresis) and FlowGated side by side.
#
#   python scripts/live.py                     # uses results/best_params.json if it exists
#   python scripts/live.py --params my.json --camera 1
# Keys: q / Esc quit, f toggle flow drawing.
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusedai.flow import FaceFlowTracker, FlowConfig  # noqa: E402
from focusedai.frame_model import FrameClassifier  # noqa: E402
from focusedai.policies import AWAY, EmaSchmitt, FlowGated, RawArgmax  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="weights/best.pt")
    ap.add_argument("--params", default="results/best_params.json")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    clf = FrameClassifier(args.ckpt, device=args.device)
    ai = clf.away_index
    params = {}
    if os.path.exists(args.params):
        params = json.load(open(args.params))
        print(f"using tuned parameters from {args.params}")
    pols = {
        "raw": RawArgmax(labels=clf.labels),
        "EMA+hyst": EmaSchmitt(**{**dict(away_index=ai), **params.get("EmaSchmitt", {})}),
        "FlowGated": FlowGated(**{**dict(away_index=ai), **params.get("FlowGated", {})}),
    }
    for p in pols.values():
        p.reset()
    tracker = FaceFlowTracker(FlowConfig())
    fg = pols["FlowGated"]

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit("Could not open camera")
    draw_flow, t_last, fps = True, time.perf_counter(), 0.0
    mag_hist = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        f = tracker.update(gray)
        p = clf(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        dec = {k: pol.step(p, f) for k, pol in pols.items()}

        vis = bgr.copy()
        H, W = vis.shape[:2]
        if tracker.box is not None:
            x, y, w, h = tracker.box
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0) if f["face"] else (0, 0, 255), 1)
        if draw_flow and tracker.last_flow is not None:
            for (x0, y0), (x1, y1) in zip(*tracker.last_flow):
                cv2.circle(vis, (int(x1), int(y1)), 2, (0, 165, 255), -1)
                cv2.line(vis, (int(x1), int(y1)), (int(x1 + 6 * (x1 - x0)), int(y1 + 6 * (y1 - y0))), (0, 165, 255), 1)
        # mirror for a natural view, then draw the HUD
        vis = cv2.flip(vis, 1)
        mag_hist = (mag_hist + [f["mag"]])[-W:]
        cv2.rectangle(vis, (0, H - 110), (W, H), (0, 0, 0), -1)
        scale = 40.0 / max(fg.tau_m * 3, 1e-6)
        for i in range(1, len(mag_hist)):
            cv2.line(vis, (i - 1, H - 70 - int(min(mag_hist[i - 1] * scale, 40))), (i, H - 70 - int(min(mag_hist[i] * scale, 40))), (0, 165, 255), 1)
        ty = H - 70 - int(fg.tau_m * scale)
        cv2.line(vis, (0, ty), (W, ty), (120, 120, 120), 1)
        y = H - 48
        for k, d in dec.items():
            col = (60, 60, 230) if d == AWAY else (80, 200, 80)
            cv2.putText(vis, f"{k}: {'AWAY' if d == AWAY else 'on-screen'}", (10 + 210 * list(dec).index(k), y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        now = time.perf_counter(); fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6); t_last = now
        cv2.putText(vis, f"p(away)={p[ai]:.2f}  motion={f['mag']:.3f}  gate={'OPEN' if fg.gate else 'closed'}  "
                         f"face={'yes' if f['face'] else 'NO'}  pts={f['npts']}  {fps:4.1f} FPS",
                    (10, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        cv2.imshow("focusedAI live (q to quit, f flow)", vis)
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q")):
            break
        if k == ord("f"):
            draw_flow = not draw_flow
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
