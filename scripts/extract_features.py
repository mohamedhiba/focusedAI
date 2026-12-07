# scripts/extract_features.py — run the frozen classifier and the LK tracker over every clip once.
#
#   python scripts/extract_features.py --ckpt weights/best.pt --clips clips --out cache
#
# Writes cache/<clip_id>.npz with: t, logits (N,C), probs (N,C) with the demo calibration,
# labels, and every FaceFlowTracker feature (face, valid, dx, dy, mag, frac, npts, fw, fx, fy, ms).
# Policies are then evaluated from the cache in seconds (scripts/run_eval.py).
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusedai.clips import list_clips  # noqa: E402
from focusedai.flow import FEATURE_KEYS, FaceFlowTracker, FlowConfig  # noqa: E402
from focusedai.frame_model import FrameClassifier  # noqa: E402


def process(clip, clf: FrameClassifier, cfg: FlowConfig, batch: int = 64):
    cap = cv2.VideoCapture(clip.video)
    tracker = FaceFlowTracker(cfg)
    rows, logits, buf = [], [], []
    clf_ms = 0.0

    def flush():
        nonlocal clf_ms
        if buf:
            t0 = time.perf_counter()
            logits.append(clf.logits_batch(buf))
            clf_ms += (time.perf_counter() - t0) * 1000.0
            buf.clear()

    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rows.append(tracker.update(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
        buf.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if len(buf) >= batch:
            flush()
    flush()
    cap.release()
    n = min(len(rows), len(clip.t))
    lg = np.concatenate(logits)[:n]
    feats = {k: np.array([r[k] for r in rows[:n]], dtype=np.float32) for k in FEATURE_KEYS}
    return dict(t=clip.t[:n], logits=lg, probs=clf.calibrate(lg), labels=np.array(clf.labels),
                clf_ms_per_frame=np.float32(clf_ms / max(n, 1)), **feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="weights/best.pt")
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--all", action="store_true", help="include clips not yet verified")
    ap.add_argument("--force", action="store_true", help="recompute existing cache files")
    args = ap.parse_args()

    clips = list_clips(args.clips, verified_only=not args.all)
    if not clips:
        sys.exit(f"No {'' if args.all else 'verified '}clips in {args.clips}/")
    os.makedirs(args.out, exist_ok=True)
    clf = FrameClassifier(args.ckpt, device=args.device)
    cfg = FlowConfig()
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"flow": cfg.__dict__, "temp": clf.temp, "bias": clf.bias.tolist(), "labels": clf.labels,
                   "ckpt": args.ckpt, "device": str(clf.device)}, f, indent=2)
    for c in clips:
        out = os.path.join(args.out, f"{c.clip_id}.npz")
        if os.path.exists(out) and not args.force:
            print(f"{c.clip_id}: cached")
            continue
        t0 = time.time()
        res = process(c, clf, cfg)
        np.savez_compressed(out, **res)
        print(f"{c.clip_id}: {len(res['t'])} frames in {time.time() - t0:.1f}s | face {res['face'].mean():.0%} "
              f"| valid flow {res['valid'].mean():.0%} | flow {res['ms'].mean():.1f} ms/f "
              f"| clf {float(res['clf_ms_per_frame']):.1f} ms/f")


if __name__ == "__main__":
    main()
