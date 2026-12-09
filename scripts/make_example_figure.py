"""Running example for the report's problem statement: one real head turn, showing the
flicker of per-frame decisions and the lag of smoothing.  Writes results/example.pdf and
prints the numbers quoted in the text.

    python scripts/make_example_figure.py --clip s01_glasses_02 --t0 21 --t1 27.5
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from focusedai.clips import list_clips  # noqa: E402
from focusedai.events import events_to_states, states_to_events  # noqa: E402
from focusedai.flow import FEATURE_KEYS  # noqa: E402
from focusedai.policies import feats_to_rows, make_policy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="s01_glasses_02")
    ap.add_argument("--cache", default="cache_ft")
    ap.add_argument("--t0", type=float, default=21.0)
    ap.add_argument("--t1", type=float, default=27.5)
    ap.add_argument("--out", default="results/example.pdf")
    a = ap.parse_args()

    clip = {c.clip_id: c for c in list_clips("clips")}[a.clip]
    z = np.load(os.path.join(a.cache, f"{a.clip}.npz"))
    T = z["t"]; t = T - T[0]
    rows = feats_to_rows({k: z[k] for k in FEATURE_KEYS})
    gt = clip.gt_events()
    gts = events_to_states(gt, T, clip.labels.get("initial", 0))
    pa = z["probs"][:, 0]
    runs = {
        "per-frame (raw argmax)": make_policy("RawArgmax").run(z["probs"], rows),
        "light smoothing (s=0.8)": make_policy("EmaSchmitt", away_index=0, s=0.8, hi=0.7, lo=0.4).run(z["probs"], rows),
        "heavy smoothing (s=0.95)": make_policy("EmaSchmitt", away_index=0, s=0.95, hi=0.7, lo=0.4).run(z["probs"], rows),
    }
    w = (t >= a.t0) & (t <= a.t1)
    gtw = [(tt - T[0], k) for tt, k in gt if a.t0 <= tt - T[0] <= a.t1]
    print("ground truth in window:", [(round(x, 2), k) for x, k in gtw])
    for name, st in runs.items():
        ev = [(round(tt - T[0], 2), k) for tt, k in states_to_events(st, T) if a.t0 <= tt - T[0] <= a.t1]
        print(f"{name}: {len(ev)} switches", ev)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 3.0), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1.7]))
    axs[0].plot(t[w], pa[w], color="#555555", lw=0.9)
    axs[0].fill_between(t[w], 0, 1, where=gts[w] == 1, color="#c83c3c", alpha=0.13, step="mid", lw=0)
    axs[0].axhline(0.5, color="k", lw=0.5, ls=":")
    axs[0].set_ylim(0, 1); axs[0].set_ylabel("classifier\np(away)")
    names = ["ground truth"] + list(runs)
    cols = ["k", "#999999", "#1f5fa6", "#7b2d8b"]
    for k, name in enumerate(names):
        st = gts if k == 0 else runs[name]
        y0 = len(names) - 1 - k
        axs[1].fill_between(t[w], y0, y0 + 0.7 * st[w], step="post", color=cols[k], lw=0)
    axs[1].set_yticks([len(names) - 1 - k + 0.35 for k in range(len(names))])
    axs[1].set_yticklabels(names)
    for x, _ in gtw:
        for ax in axs:
            ax.axvline(x, color="#c83c3c", lw=0.6, ls="--")
    axs[1].set_xlabel("time in clip (s)")
    axs[1].set_xlim(a.t0, a.t1)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out); fig.savefig(a.out.replace(".pdf", ".png"), dpi=160)


if __name__ == "__main__":
    main()
