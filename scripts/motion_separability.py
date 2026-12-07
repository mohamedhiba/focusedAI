# scripts/motion_separability.py — how separable are look-away onsets from ordinary on-screen head motion?
# For each threshold on the head displacement within a short window, reports the fraction of labelled
# look-away onsets (by category) that exceed it within +-1 s, and how often the signal crosses it per
# minute far (>1.5 s) from any labelled event.
#   python scripts/motion_separability.py        # writes results/separability.tex
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusedai.clips import list_clips  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--win", type=int, default=10)
    args = ap.parse_args()
    W = args.win
    cats = ["turn", "phone", "eyes"]
    onsets = {k: [] for k in cats}
    series, minutes = [], 0.0
    for c in list_clips(args.clips):
        z = np.load(os.path.join(args.cache, f"{c.clip_id}.npz"))
        t = z["t"]
        d = np.stack([np.where(z["valid"] > 0, z["dx"], 0), np.where(z["valid"] > 0, z["dy"], 0)], 1)
        cs = np.vstack([[0, 0], np.cumsum(d, 0)])
        w = np.concatenate([np.zeros(W - 1), np.hypot(*(cs[W:] - cs[:-W]).T)])
        ev = sorted(c.labels["events"], key=lambda e: e["t"])
        near = np.zeros(len(t), bool)
        for e in ev:
            near |= np.abs(t - e["t"]) < 1.5
        for e in ev:
            if e["type"] == "away" and e.get("cat") in onsets:
                onsets[e["cat"]].append(w[np.abs(t - e["t"]) < 1.0].max())
        series.append((w, near))
        minutes += (t[-1] - t[0]) / 60
    lines = [r"\begin{tabular}{rrrrr}", r"\toprule",
             r"Threshold (face widths) & turns detected & phone detected & eyes detected & bursts/min on screen \\",
             r"\midrule"]
    for x in [0.03, 0.05, 0.08, 0.12, 0.16]:
        det = [np.mean(np.array(onsets[k]) > x) for k in cats]
        fa = sum(((w[1:] > x) & (w[:-1] <= x) & ~nr[1:]).sum() for w, nr in series) / minutes
        lines.append(f"{x:.2f} & {det[0]:.2f} & {det[1]:.2f} & {det[2]:.2f} & {fa:.1f} \\\\")
        print(f"thr {x:.2f}: turn {det[0]:.2f} phone {det[1]:.2f} eyes {det[2]:.2f} | {fa:.1f} bursts/min")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(args.out, exist_ok=True)
    open(os.path.join(args.out, "separability.tex"), "w").write("\n".join(lines) + "\n")
    print("n onsets:", {k: len(v) for k, v in onsets.items()})


if __name__ == "__main__":
    main()
