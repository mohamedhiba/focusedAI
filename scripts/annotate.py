# scripts/annotate.py — frame-accurate labelling of look-away events in a recorded clip.
#
#   python scripts/annotate.py clips/s01_normal_01
#
# Rule: "away" = first frame where the head or eyes clearly start leaving the screen.
#       "back" = first frame where the gaze is back on the screen.
#
# Everything can be done with the mouse (clickable buttons, click the timeline to seek), so a
# person or a computer-use agent can operate it. Keyboard shortcuts do the same:
#   space play/pause   a/d -1/+1 frame   z/c -10/+10   n/p next/prev event   ,/. nudge selected
#   m move selected here   w add AWAY here   b add BACK here   x delete selected
#   1 turn  2 phone  3 eyes  4 other (category of selected)   s save   v verify+next   Esc save+next
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusedai.clips import load_clip, save_labels  # noqa: E402

WINDOW = "ANNOTATE"
SCALE = 1.0                      # video display scale
CATS = {"1": "turn", "2": "phone", "3": "eyes", "4": "other"}
BUTTONS = [  # (label, action) in rows
    [("<<10", "z"), ("<1", "a"), ("1>", "d"), ("10>>", "c"), ("PLAY/PAUSE", " "),
     ("PREV EVENT", "p"), ("NEXT EVENT", "n")],
    [("MOVE EVENT HERE", "m"), ("NUDGE -1", ","), ("NUDGE +1", "."), ("ADD AWAY", "w"), ("ADD BACK", "b"),
     ("DELETE EVENT", "x")],
    [("CAT: TURN", "1"), ("CAT: PHONE", "2"), ("CAT: EYES", "3"), ("CAT: OTHER", "4"), ("SAVE", "s"),
     ("VERIFY + NEXT CLIP", "v")],
]
HELP = [
    "TASK: put every event on its exact frame. AWAY = first frame the head/eyes start leaving the screen.",
    "BACK = first frame the gaze is back on the screen. Click NEXT EVENT, step with <1 / 1>, then MOVE EVENT HERE.",
    "Missing event? Go to its frame and click ADD AWAY / ADD BACK. Wrong one? select it and DELETE EVENT.",
    "Events must alternate AWAY, BACK, AWAY, BACK... When every event is right, click VERIFY + NEXT CLIP.",
]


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


class Annotator:
    def __init__(self, clip_dir):
        self.clip = load_clip(clip_dir)
        self.lab = self.clip.labels
        print("loading frames ...")
        self.frames = load_frames(self.clip.video)
        self.t = self.clip.t
        self.n = min(len(self.frames), len(self.t))
        img = cv2.imdecode(self.frames[0], cv2.IMREAD_COLOR)
        self.vh, self.vw = int(img.shape[0] * SCALE), int(img.shape[1] * SCALE)
        self.W = self.vw + 560
        self.cur, self.playing, self.sel = 0, False, None
        self.message = "Click NEXT EVENT to start."
        self.done = False
        self.buttons = []           # (x1, y1, x2, y2, action)
        self.tl = None              # timeline (x1, x2, y1, y2)

    # --------------------------------------------------------------- helpers
    def events(self):
        return sorted(self.lab["events"], key=lambda e: e["t"])

    def frame_of(self, time_s):
        return int(np.clip(np.searchsorted(self.t[:self.n], time_s - 1e-9), 0, self.n - 1))

    def set_event_frame(self, e, fi):
        e["frame"], e["t"] = int(fi), round(float(self.t[fi]), 4)
        e["verified_edit"] = True

    def state_at(self, fi):
        s = self.lab.get("initial", 0)
        for e in self.events():
            if e["t"] <= self.t[fi]:
                s = 1 if e["type"] == "away" else 0
        return s

    def save(self, verified=False):
        problems = check_alternation(self.events(), self.lab.get("initial", 0))
        if verified and problems:
            self.message = "NOT VERIFIED - events must alternate AWAY/BACK: " + problems[0]
            print(self.message)
            return False
        if verified:
            self.lab["status"] = "verified"
        save_labels(self.clip.root, self.lab)
        self.message = f"Saved ({self.lab['status']}, {len(self.lab['events'])} events)."
        print(self.message)
        return True

    # --------------------------------------------------------------- actions
    def act(self, k):
        evs = self.events()
        if k == " ":
            self.playing = not self.playing
        elif k in "adzc":
            step = {"a": -1, "d": 1, "z": -10, "c": 10}[k]
            self.cur = int(np.clip(self.cur + step, 0, self.n - 1))
        elif k in "np":
            if not evs:
                self.message = "No events in this clip. Use ADD AWAY / ADD BACK."
                return
            fs = [self.frame_of(e["t"]) for e in evs]
            if k == "n":
                nxt = [i for i, f in enumerate(fs) if f > self.cur]
                i = nxt[0] if nxt else len(evs) - 1
            else:
                prv = [i for i, f in enumerate(fs) if f < self.cur]
                i = prv[-1] if prv else 0
            self.sel, self.cur = evs[i], fs[i]
            self.message = f"Selected event {i + 1}/{len(evs)}. Step to the right frame, then MOVE EVENT HERE."
        elif k in ",." and self.sel is not None:
            self.set_event_frame(self.sel, int(np.clip(self.frame_of(self.sel["t"]) + (1 if k == "." else -1), 0, self.n - 1)))
            self.cur = self.sel["frame"]
        elif k == "m" and self.sel is not None:
            self.set_event_frame(self.sel, self.cur)
            self.message = f"Moved {self.sel['type'].upper()} to frame {self.cur}."
        elif k in "wb":
            e = {"type": "away" if k == "w" else "back", "cat": "turn"}
            if k == "b":
                prev_aw = [x for x in evs if x["type"] == "away" and x["t"] <= self.t[self.cur]]
                if prev_aw:
                    e["cat"] = prev_aw[-1].get("cat", "turn")
            self.set_event_frame(e, self.cur)
            self.lab["events"].append(e)
            self.sel = e
            self.message = f"Added {e['type'].upper()} at frame {self.cur}."
        elif k == "x" and self.sel is not None:
            self.lab["events"].remove(self.sel)
            self.message = "Deleted the selected event."
            self.sel = None
        elif k in CATS and self.sel is not None:
            self.sel["cat"] = CATS[k]
            self.message = f"Category set to {CATS[k]}."
        elif k == "s":
            self.save()
        elif k == "v":
            if self.save(verified=True):
                self.done = True
        elif k == "esc":
            self.save()
            self.done = True
        elif k in ",.mx1234" and self.sel is None:
            self.message = "Select an event first (NEXT EVENT / PREV EVENT)."

    def on_mouse(self, ev, x, y, flags, param):
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        for x1, y1, x2, y2, a in self.buttons:
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.act(a)
                return
        if self.tl:
            tx1, tx2, ty1, ty2 = self.tl
            if tx1 <= x <= tx2 and ty1 - 10 <= y <= ty2 + 10:
                self.cur = int(round((x - tx1) / (tx2 - tx1) * (self.n - 1)))
                self.playing = False

    # --------------------------------------------------------------- drawing
    def draw(self):
        img = cv2.imdecode(self.frames[self.cur], cv2.IMREAD_COLOR)
        img = cv2.resize(img, (self.vw, self.vh))
        panel_h = 330
        canvas = np.full((self.vh + panel_h, self.W, 3), 30, np.uint8)
        canvas[:self.vh, :self.vw] = img
        st = self.state_at(self.cur)
        cv2.rectangle(canvas, (0, 0), (360, 46), (0, 0, 0), -1)
        cv2.putText(canvas, "LABEL HERE: " + ("AWAY" if st else "ON-SCREEN"), (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (60, 60, 255) if st else (80, 220, 80), 2)
        # side info (right of the video if there is room)
        y = self.vh + 30
        info = (f"CLIP {self.clip.clip_id}   FRAME {self.cur}/{self.n - 1}   TIME {self.t[self.cur]:6.2f}s   "
                f"STATUS {self.lab.get('status', '').upper()}   EVENTS {len(self.lab['events'])}")
        cv2.putText(canvas, info, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        if self.sel is not None:
            s = (f"SELECTED: {self.sel['type'].upper()} [{self.sel.get('cat', '?')}] at frame {self.sel['frame']} "
                 f"({self.sel['t']:.2f}s)" + (f"   spoken cue: '{self.sel['cue']}'" if self.sel.get("cue") else ""))
            cv2.putText(canvas, s, (10, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.putText(canvas, self.message[:130], (10, y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 120), 1)
        # timeline
        tx1, tx2, ty1, ty2 = 10, self.W - 10, y + 70, y + 100
        self.tl = (tx1, tx2, ty1, ty2)
        X = lambda fi: int(tx1 + (tx2 - tx1) * fi / max(self.n - 1, 1))
        cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), (70, 70, 70), -1)
        evs = self.events()
        state, last = self.lab.get("initial", 0), 0
        for e in evs + [None]:
            fi = self.frame_of(e["t"]) if e else self.n - 1
            if state:
                cv2.rectangle(canvas, (X(last), ty1), (X(fi), ty2), (60, 60, 160), -1)
            if e:
                state, last = (1 if e["type"] == "away" else 0), fi
        for d in self.lab.get("distractors", []):
            cv2.rectangle(canvas, (X(self.frame_of(d["start"])), ty2 + 2), (X(self.frame_of(d["end"])), ty2 + 8), (150, 150, 150), -1)
        for e in evs:
            col = (0, 0, 255) if e["type"] == "away" else (0, 220, 0)
            fx = X(self.frame_of(e["t"]))
            cv2.line(canvas, (fx, ty1 - 6), (fx, ty2 + 6), col, 4 if e is self.sel else 2)
        cv2.line(canvas, (X(self.cur), ty1 - 10), (X(self.cur), ty2 + 10), (255, 255, 255), 2)
        cv2.putText(canvas, "timeline (click to jump): red=AWAY event, green=BACK event, dark-red fill=away period, grey=distractor",
                    (tx1, ty2 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        # buttons
        self.buttons = []
        by = ty2 + 42
        for row in BUTTONS:
            bx = 10
            for label, a in row:
                w = 22 + 11 * len(label)
                cv2.rectangle(canvas, (bx, by), (bx + w, by + 34), (90, 90, 90), -1)
                cv2.rectangle(canvas, (bx, by), (bx + w, by + 34), (220, 220, 220), 1)
                cv2.putText(canvas, label, (bx + 10, by + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                self.buttons.append((bx, by, bx + w, by + 34, a))
                bx += w + 8
            by += 44
        hy = 30
        cv2.putText(canvas, "HOW TO ANNOTATE", (self.vw + 15, hy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 220, 255), 2)
        words = " ".join(HELP).split()
        line = ""
        for w_ in words:
            if len(line) + len(w_) > 58:
                hy += 22; cv2.putText(canvas, line, (self.vw + 15, hy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1); line = ""
            line += w_ + " "
        hy += 22; cv2.putText(canvas, line, (self.vw + 15, hy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1)
        return canvas

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(WINDOW, 0, 0)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        keymap = {27: "esc"}
        while not self.done:
            cv2.imshow(WINDOW, self.draw())
            k = cv2.waitKey(33 if self.playing else 30)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                self.save()
                break
            if self.playing:
                self.cur = min(self.cur + 1, self.n - 1)
                self.playing = self.cur < self.n - 1
            if k == -1:
                continue
            k &= 0xFF
            key = keymap.get(k, chr(k) if 32 <= k < 127 else None)
            if key:
                self.act(key)
        cv2.destroyAllWindows()
        for _ in range(3):
            cv2.waitKey(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir")
    args = ap.parse_args()
    Annotator(args.clip_dir).run()


if __name__ == "__main__":
    main()
