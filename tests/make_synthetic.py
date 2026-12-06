# tests/make_synthetic.py — SYNTHETIC clips + caches for testing the evaluation pipeline end to end.
# Nothing here is real data: never report these numbers.
#
#   python tests/make_synthetic.py --out synthetic --n 8
#   python scripts/run_eval.py --clips synthetic/clips --cache synthetic/cache --out synthetic/results
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusedai.clips import save_labels, write_timestamps  # noqa: E402


def make_clip(rng, seconds=40.0, fps=30.0):
    n = int(seconds * fps)
    t = np.arange(n) / fps + rng.normal(0, 0.002, n).cumsum() * 0
    events, distract, t0 = [], [], 3.0
    while t0 < seconds - 6:
        if rng.random() < 0.75:
            dur = rng.uniform(1.5, 4)
            cat = rng.choice(["turn", "turn", "phone", "eyes"])
            events += [dict(t=round(t0, 3), type="away", cat=cat), dict(t=round(t0 + dur, 3), type="back", cat=cat)]
        else:
            dur = rng.uniform(2, 3)
            distract.append(dict(start=round(t0, 3), end=round(t0 + dur, 3), cat="nod"))
        t0 += dur + rng.uniform(2.5, 5)
    away = np.zeros(n, bool)
    for a, b in zip(events[::2], events[1::2]):
        away[(t >= a["t"]) & (t < b["t"])] = True
    # classifier: lags ~0.15 s, noisy, misses some eyes-only glances, occasional flicker bursts
    lag = int(0.15 * fps)
    p = np.where(np.roll(away, lag), 0.75, 0.15) + rng.normal(0, 0.08, n)
    for a, b in zip(events[::2], events[1::2]):
        if a["cat"] == "eyes" and rng.random() < 0.5:
            p[(t >= a["t"]) & (t < b["t"] + 0.2)] = 0.25 + rng.normal(0, 0.08, ((t >= a["t"]) & (t < b["t"] + 0.2)).sum())
    for _ in range(int(seconds / 8)):
        i = rng.integers(0, n - 6)
        p[i:i + rng.integers(2, 6)] = 0.85 if not away[i] else 0.15
    p = np.clip(p, 0.01, 0.99)
    probs = np.stack([p, (1 - p) * 0.7, (1 - p) * 0.3], 1).astype(np.float32)
    # motion: bumps at head turns (not eyes-only) and during distractors; face lost in big turns
    dx = rng.normal(0, 0.0015, n); dy = rng.normal(0, 0.0015, n)
    face = np.ones(n)
    for a, b in zip(events[::2], events[1::2]):
        if a["cat"] != "eyes":   # head goes one way and comes back the other way
            ang = rng.uniform(0, 2 * np.pi) if a["cat"] == "turn" else np.pi / 2
            for e, sgn in ((a, 1), (b, -1)):
                bump = 0.03 * np.exp(-0.5 * ((t - e["t"] - 0.05) / 0.08) ** 2)
                dx += sgn * np.cos(ang) * bump; dy += sgn * np.sin(ang) * bump
    for a, b in zip(events[::2], events[1::2]):
        if a["cat"] == "turn" and rng.random() < 0.5:
            face[(t >= a["t"] + 0.2) & (t < b["t"])] = 0
    for d in distract:
        mid = (d["start"] + d["end"]) / 2
        dy += 0.02 * np.exp(-0.5 * ((t - mid) / 0.3) ** 2) * np.sin(8 * (t - mid))   # nod: up and down
    feats = dict(face=face, valid=np.ones(n), dx=dx, dy=dy, mag=np.hypot(dx, dy), frac=np.ones(n),
                 npts=np.full(n, 40.0), fw=np.full(n, 150.0), fx=np.full(n, 0.5), fy=np.full(n, 0.5),
                 ms=np.full(n, 3.0))
    return t, probs, {k: v.astype(np.float32) for k, v in feats.items()}, events, distract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(args.out, "cache"), exist_ok=True)
    for k in range(args.n):
        cid = f"synthetic_{k:02d}"
        d = os.path.join(args.out, "clips", cid)
        os.makedirs(d, exist_ok=True)
        t, probs, feats, events, distract = make_clip(rng)
        write_timestamps(os.path.join(d, "frames.csv"), t)
        save_labels(d, dict(clip_id=cid, status="verified", initial=0, events=events, distractors=distract,
                            prompts=[], meta=dict(synthetic=True)))
        np.savez_compressed(os.path.join(args.out, "cache", f"{cid}.npz"), t=t, probs=probs, logits=np.log(probs),
                            labels=np.array(["distracted", "focused", "neutral"]), clf_ms_per_frame=np.float32(5.0), **feats)
    print(f"wrote {args.n} SYNTHETIC clips to {args.out}/")


if __name__ == "__main__":
    main()
