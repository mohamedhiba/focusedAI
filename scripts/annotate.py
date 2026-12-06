# scripts/annotate.py — frame-accurate labelling of look-away events in a recorded clip.
#
#   python scripts/annotate.py clips/s01_day_c01
#
# Rule: "away" = first frame where your head or eyes clearly start leaving the screen.
#       "back" = first frame where your gaze is back on the screen.
# The recorder's spoken cues are pre-filled (they come ~0.3-1 s before you actually move):
# jump to each one with n/p and nudge it onto the right frame with , and .
#
# Keys
#   space play/pause      a / d  -1 / +1 frame      z / c  -10 / +10 frames
#   n / p  next / previous event (selects it)       , / .  move selected event -1 / +1 frame
#   m      move selected event to the current frame
#   w  add "away" here    b  add "back" here         x  delete selected event
#   1-4    set category of selected event (1 turn, 2 phone, 3 eyes, 4 other)
#   s  save    v  save as VERIFIED (only verified clips are used in results)    Esc  quit (saves)
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusedai.clips import load_clip, save_labels  # noqa: E402

CATS = {ord("1"): "turn", ord("2"): "phone", ord("3"): "eyes", ord("4"): "other"}
PANEL = 150


def load_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
    cap.release()
    return frames


def check_alternation(events, initial=0):
    state, problems = initial, []
    for e in events:
        want = "away" if state == 0 else "back"
        if e["type"] != want:
            problems.append(f"t={e['t']:.2f}s: '{e['type']}' but expected '{want}'")
        state = 1 if e["type"] == "away" else 0
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir")
    args = ap.parse_args()
    clip = load_clip(args.clip_dir)
    lab = clip.labels
    print("loading frames ...")
    frames = load_frames(clip.video)
    t = clip.t
    n = min(len(frames), len(t))
    if len(frames) != len(t):
        print(f"warning: video has {len(frames)} frames, frames.csv has {len(t)}; using {n}")
    cur, playing, sel = 0, False, None
    W = cv2.imdecode(frames[0], cv2.IMREAD_COLOR).shape[1]

    def frame_of(time_s):
        return int(np.clip(np.searchsorted(t[:n], time_s - 1e-9), 0, n - 1))

    def set_event_frame(e, fi):
        e["frame"], e["t"] = int(fi), round(float(t[fi]), 4)
        e["verified_edit"] = True

    def draw():
        img = cv2.imdecode(frames[cur], cv2.IMREAD_COLOR)
        H = img.shape[0]
        canvas = np.zeros((H + PANEL, W, 3), np.uint8)
        canvas[:H] = img
        # state at cursor (from events)
        state = lab.get("initial", 0)
        for e in sorted(lab["events"], key=lambda e: e["t"]):
            if e["t"] <= t[cur]:
                state = 1 if e["type"] == "away" else 0
        cv2.putText(canvas, "AWAY" if state else "on-screen", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 0, 255) if state else (0, 200, 0), 2)
        y0 = H + 20
        x = lambda fi: int(10 + (W - 20) * fi / max(n - 1, 1))
        cv2.line(canvas, (10, y0 + 30), (W - 10, y0 + 30), (120, 120, 120), 1)
        for d in lab.get("distractors", []):
            cv2.rectangle(canvas, (x(frame_of(d["start"])), y0 + 22), (x(frame_of(d["end"])), y0 + 38), (90, 90, 90), -1)
        for p in lab.get("prompts", []):
            cv2.line(canvas, (x(p["frame"]), y0 + 40), (x(p["frame"]), y0 + 46), (160, 160, 160), 1)
        for i, e in enumerate(sorted(lab["events"], key=lambda e: e["t"])):
            col = (0, 0, 255) if e["type"] == "away" else (0, 200, 0)
            fx = x(frame_of(e["t"]))
            cv2.line(canvas, (fx, y0 + 12), (fx, y0 + 48), col, 3 if e is sel else 1)
        cv2.line(canvas, (x(cur), y0 + 5), (x(cur), y0 + 55), (255, 255, 255), 1)
        info = f"frame {cur}/{n - 1}  t={t[cur]:6.2f}s  status={lab.get('status')}  events={len(lab['events'])}"
        cv2.putText(canvas, info, (10, y0 + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if sel is not None:
            s = f"selected: {sel['type']} [{sel.get('cat', '?')}] at {sel['t']:.2f}s (frame {sel['frame']})"
            if sel.get("cue"):
                s += f"  cue='{sel['cue']}'"
            cv2.putText(canvas, s, (10, y0 + 97), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(canvas, "spc play a/d z/c step n/p event ,/. nudge m move w/b add x del 1-4 cat s save v verify",
                    (10, y0 + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        cv2.imshow("focusedAI annotate", canvas)

    def save(verified=False):
        problems = check_alternation(sorted(lab["events"], key=lambda e: e["t"]), lab.get("initial", 0))
        if verified and problems:
            print("Not marked verified; events must alternate away/back:\n  " + "\n  ".join(problems))
            verified = False
        if verified:
            lab["status"] = "verified"
        save_labels(clip.root, lab)
        print(f"saved ({lab['status']}, {len(lab['events'])} events)")

    while True:
        draw()
        k = cv2.waitKey(33 if playing else 0) & 0xFF
        if playing and k == 255:
            cur = min(cur + 1, n - 1)
            playing = cur < n - 1
            continue
        evs = sorted(lab["events"], key=lambda e: e["t"])
        if k == 27:
            save(); break
        elif k == ord(" "):
            playing = not playing
        elif k == ord("a"): cur = max(cur - 1, 0)
        elif k == ord("d"): cur = min(cur + 1, n - 1)
        elif k == ord("z"): cur = max(cur - 10, 0)
        elif k == ord("c"): cur = min(cur + 10, n - 1)
        elif k in (ord("n"), ord("p")) and evs:
            fs = [frame_of(e["t"]) for e in evs]
            if k == ord("n"):
                nxt = [i for i, f in enumerate(fs) if f > cur]
                i = nxt[0] if nxt else len(evs) - 1
            else:
                prv = [i for i, f in enumerate(fs) if f < cur]
                i = prv[-1] if prv else 0
            sel, cur = evs[i], fs[i]
        elif k in (ord(","), ord(".")) and sel is not None:
            set_event_frame(sel, int(np.clip(frame_of(sel["t"]) + (1 if k == ord(".") else -1), 0, n - 1)))
            cur = sel["frame"]
        elif k == ord("m") and sel is not None:
            set_event_frame(sel, cur)
        elif k in (ord("w"), ord("b")):
            e = {"type": "away" if k == ord("w") else "back", "cat": "turn"}
            if k == ord("b"):   # inherit the category of the preceding away event
                prev_aw = [x for x in evs if x["type"] == "away" and x["t"] <= t[cur]]
                if prev_aw:
                    e["cat"] = prev_aw[-1].get("cat", "turn")
            set_event_frame(e, cur)
            lab["events"].append(e); sel = e
        elif k == ord("x") and sel is not None:
            lab["events"].remove(sel); sel = None
        elif k in CATS and sel is not None:
            sel["cat"] = CATS[k]
        elif k == ord("s"):
            save()
        elif k == ord("v"):
            save(verified=True)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
