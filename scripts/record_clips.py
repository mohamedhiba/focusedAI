# scripts/record_clips.py — record webcam clips with spoken look-away cues.
#
# A random script of actions is read out loud (macOS `say`), so you never need to look at the
# screen to know what to do: "left" / "right" / "phone" / "up" / "eyes left" / "eyes right" mean
# look away that way until you hear "back". "nod", "lean back", "touch face", "stretch" are
# distractors: do them while still looking at the screen. The cue times are saved as approximate
# ("prompted") labels; fix them to the exact frames afterwards with scripts/annotate.py.
#
#   python scripts/record_clips.py --id s01_day_c01 --seconds 45
#   python scripts/record_clips.py --id s01_free_c01 --seconds 60 --free   # no cues, label by hand
import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusedai.clips import save_labels, write_timestamps  # noqa: E402

AWAY_ACTIONS = {  # spoken cue -> category used in the analysis
    "left": "turn", "right": "turn", "up": "turn", "phone": "phone",
    "eyes left": "eyes", "eyes right": "eyes",
}
DISTRACTORS = {"nod": "nod", "lean back": "lean", "touch face": "touch", "stretch": "stretch"}


def say(text: str):
    if platform.system() == "Darwin" and shutil.which("say"):
        subprocess.Popen(["say", "-r", "210", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        print("\a", text.upper(), flush=True)


def make_script(seconds: float, rng: random.Random, n_away: int, n_distract: int, eyes: bool):
    """List of (t_start, kind, cue, duration) covering the clip, starting after 3 s on-screen."""
    away = [c for c in AWAY_ACTIONS if eyes or AWAY_ACTIONS[c] != "eyes"]
    acts = [("away", rng.choice(away)) for _ in range(n_away)] + \
           [("distract", rng.choice(list(DISTRACTORS))) for _ in range(n_distract)]
    rng.shuffle(acts)
    script, t = [], 3.0
    for kind, cue in acts:
        dur = rng.uniform(1.5, 4.0) if kind == "away" else rng.uniform(2.0, 3.0)
        if t + dur + 2.0 > seconds:
            break
        script.append((t, kind, cue, dur))
        t += dur + rng.uniform(2.5, 5.0)
    return script


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="clip id, e.g. s01_day_c01 (subject_condition_clip)")
    ap.add_argument("--out", default="clips")
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--n_away", type=int, default=5)
    ap.add_argument("--n_distract", type=int, default=2)
    ap.add_argument("--no_eyes", action="store_true", help="leave out eyes-only glances")
    ap.add_argument("--free", action="store_true", help="no cues: behave naturally, label later")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--note", default="", help="free text: lighting, glasses, ...")
    args = ap.parse_args()

    clip_dir = os.path.join(args.out, args.id)
    if os.path.exists(os.path.join(clip_dir, "video.mp4")):
        sys.exit(f"{clip_dir} already has a recording; pick another --id")
    os.makedirs(clip_dir, exist_ok=True)

    rng = random.Random(args.seed)
    script = [] if args.free else make_script(args.seconds, rng, args.n_away, args.n_distract, not args.no_eyes)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        sys.exit("Could not open camera (on macOS, allow camera access for your terminal app).")
    for _ in range(15):          # let auto-exposure settle
        cap.read()
    ok, frame = cap.read()
    if not ok:
        sys.exit("Camera returned no frames")
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(os.path.join(clip_dir, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))

    print(f"Recording {args.seconds:.0f}s to {clip_dir}. Look at the screen. Cues are spoken. Esc aborts.")
    say("recording")
    time.sleep(0.8)

    ts, prompts, events, distractors = [], [], [], []
    queue = []   # (time, cue, payload)
    for t0, kind, cue, dur in script:
        queue.append((t0, cue, ("start", kind, cue)))
        if kind == "away":
            queue.append((t0 + dur, "back", ("end", kind, cue)))
        else:
            queue.append((t0 + dur, "", ("end", kind, cue)))
    queue.sort()
    open_distract = None
    aborted = False
    start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.perf_counter() - start
        writer.write(frame)
        ts.append(t)
        while queue and queue[0][0] <= t:
            _, cue, (edge, kind, name) = queue.pop(0)
            if cue:
                say(cue)
            prompts.append({"t": round(t, 4), "frame": len(ts) - 1, "cue": cue or f"end {name}", "kind": kind})
            if kind == "away":
                events.append({"t": round(t, 4), "frame": len(ts) - 1, "type": "away" if edge == "start" else "back",
                               "cat": AWAY_ACTIONS[name], "cue": name})
            elif edge == "start":
                open_distract = (t, DISTRACTORS[name])
            elif open_distract:
                distractors.append({"start": round(open_distract[0], 4), "end": round(t, 4), "cat": open_distract[1]})
                open_distract = None
        prev = cv2.flip(cv2.resize(frame, (w // 2, h // 2)), 1)
        nxt = f"next: {queue[0][1] or 'end ' + queue[0][2][2]} in {queue[0][0] - t:4.1f}s" if queue else ""
        cv2.putText(prev, f"REC {t:5.1f}/{args.seconds:.0f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(prev, nxt, (8, h // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("focusedAI recorder", prev)
        if (cv2.waitKey(1) & 0xFF) == 27:
            aborted = True
            break
        if t >= args.seconds:
            break
    cap.release(); writer.release(); cv2.destroyAllWindows()
    say("done")

    if aborted:
        shutil.rmtree(clip_dir)
        sys.exit("Aborted; nothing saved.")
    # An away cue whose "back" never came (clip ended) would leave the state hanging: drop it.
    if events and events[-1]["type"] == "away":
        events.pop()
    write_timestamps(os.path.join(clip_dir, "frames.csv"), ts)
    fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 0
    save_labels(clip_dir, {
        "clip_id": args.id, "status": "prompted", "initial": 0,
        "events": events, "distractors": distractors, "prompts": prompts,
        "meta": {"seconds": ts[-1] if ts else 0, "frames": len(ts), "fps": round(fps, 2),
                 "size": [w, h], "free": args.free, "seed": args.seed, "note": args.note},
    })
    print(f"Saved {len(ts)} frames ({fps:.1f} FPS), {len(events)} cued events, {len(distractors)} distractors.")
    print(f"Next: python scripts/annotate.py {clip_dir}")


if __name__ == "__main__":
    main()
