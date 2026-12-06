# scripts/record_session.py — a whole recording session, hands-free.
#
#   python scripts/record_session.py               # 12 clips, about 15 minutes
#   python scripts/record_session.py --clips 4     # shorter session
#
# Everything is spoken: setup instructions before each clip, then the look-away cues
# ("left", "right", "up", "phone", "eyes left", "eyes right" ... "back"; distractors "nod",
# "lean back", "touch face", "stretch" while still looking at the screen).
# Each clip is saved automatically to clips/<subject>_<condition>_<nn>/.
# In the preview window: Space = start the next clip now, P = pause, Esc = end the session
# (during a clip, Esc discards only that clip).
import argparse
import os
import random
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from record_clips import make_script, open_camera, record_clip, say  # noqa: E402
from focusedai.flow import FlowConfig, haar_detector  # noqa: E402

WINDOW = "focusedAI recording session"

# (condition id, spoken setup instruction, seconds, free clip?)
PLAN = [
    ("normal", "Sit normally and look at the screen.", 45, False),
    ("normal", "Same position as before.", 45, False),
    ("normal", "Same position again.", 45, False),
    ("far", "Lean back or move your chair back a little, so you sit further from the camera.", 45, False),
    ("far", "Stay further back.", 45, False),
    ("close", "Now sit a bit closer to the camera than usual.", 45, False),
    ("close", "Stay close.", 45, False),
    ("glasses", "If you have glasses, put them on now. If not, sit normally.", 45, False),
    ("glasses", "Same as before.", 45, False),
    ("normal", "Sit normally again.", 45, False),
    ("free", "This clip has no cues. For one minute, use your computer naturally, and look away "
             "whenever you would normally, for example at your phone or around the room.", 60, True),
    ("free", "One more natural minute. Behave as you normally would while studying.", 60, True),
]


def next_id(out, subject, cond):
    n = 1
    while os.path.exists(os.path.join(out, f"{subject}_{cond}_{n:02d}")):
        n += 1
    return f"{subject}_{cond}_{n:02d}"


def wait_screen(cap, seconds, lines):
    """Show the camera with instructions for `seconds`. Returns 'go', 'quit'."""
    end = time.time() + seconds
    paused = False
    while True:
        ok, frame = cap.read()
        if not ok:
            return "quit"
        prev = cv2.flip(cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2)), 1)
        left = end - time.time()
        for i, l in enumerate(lines + [("PAUSED - press P" if paused else f"starting in {max(left, 0):4.1f}s  (Space = now)")]):
            cv2.putText(prev, l, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imshow(WINDOW, prev)
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            return "quit"
        if k == ord(" "):
            return "go"
        if k == ord("p"):
            paused = not paused
            if not paused:
                end = time.time() + 5
        if not paused and left <= 0:
            return "go"


def face_check(cap, detect, seconds=4.0):
    seen = n = 0
    end = time.time() + seconds
    while time.time() < end:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        box = detect(gray)
        n += 1; seen += box is not None
        prev = cv2.flip(frame, 1)
        if box is not None:
            x, y, w, h = box
            W = frame.shape[1]
            cv2.rectangle(prev, (W - x - w, y), (W - x, y + h), (0, 255, 0), 2)
        cv2.putText(prev, "Face check: look at the screen", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(WINDOW, cv2.resize(prev, (prev.shape[1] // 2, prev.shape[0] // 2)))
        cv2.waitKey(1)
    return seen / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="s01")
    ap.add_argument("--out", default="clips")
    ap.add_argument("--clips", type=int, default=len(PLAN), help="record the first N clips of the plan")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--pause", type=float, default=8.0, help="seconds between clips")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    cap = open_camera(args.camera)
    detect = haar_detector(FlowConfig())

    say("Hi. This session records short clips. I will tell you when to look away and when to look back. "
        "First, look at the screen so I can check that I see your face.")
    time.sleep(6)
    for attempt in range(3):
        rate = face_check(cap, detect)
        print(f"face check: face visible in {rate:.0%} of frames")
        if rate >= 0.7:
            say("Good, I can see your face.")
            break
        say("I cannot see your face well. Face the camera, and add some light in front of you if you can. Checking again.")
        time.sleep(5)
    else:
        say("Your face is still hard to see. I will record anyway.")
    time.sleep(2)

    plan = PLAN[:args.clips]
    saved = []
    for i, (cond, instr, secs, free) in enumerate(plan):
        if i == 6 and len(plan) > 7:
            say("Halfway there. Take a short break. The next clip starts in 30 seconds, or press space.")
            if wait_screen(cap, 30, ["Break"]) == "quit":
                break
        cid = next_id(args.out, args.subject, cond)
        say(f"Clip {i + 1} of {len(plan)}. {instr} Starting soon.")
        if wait_screen(cap, args.pause + (6 if free else 0), [f"Clip {i + 1}/{len(plan)}: {cid}", instr[:60]]) == "quit":
            break
        script = [] if free else make_script(secs, rng, 5, 2, True)
        seed = rng.randrange(10 ** 6)
        res = record_clip(cap, os.path.join(args.out, cid), cid, secs, script, free, seed,
                          note=f"session condition: {cond}", window=WINDOW)
        if res is None:
            say("Clip discarded.")
            print(f"{cid}: discarded")
            continue
        saved.append(res)
        print(f"{cid}: saved {res['frames']} frames at {res['fps']:.1f} FPS, {res['events']} cued events")
        say("Saved.")
        time.sleep(1.0)

    cap.release(); cv2.destroyAllWindows()
    say(f"Session complete. {len(saved)} clips saved. Thank you.")
    print(f"\nSaved {len(saved)} clips to {args.out}/:")
    for r in saved:
        print(f"  {r['clip_id']}  {r['frames']} frames  {r['events']} events")


if __name__ == "__main__":
    main()
