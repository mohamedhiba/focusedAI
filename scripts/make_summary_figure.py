"""Summary figure for the report: held-out event F1 (95% bootstrap CI over clips) of the main
methods with the original frozen classifier and with the per-fold fine-tuned classifier.
Writes results/summary.pdf.

    python scripts/make_summary_figure.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROWS = [  # (label, results dir, method key)
    ("Raw argmax", "results", "RawArgmax"),
    ("EMA + hysteresis", "results", "EmaSchmitt"),
    ("FlowGated (proposed)", "results", "FlowGated"),
    ("FlowReturn (motion only)", "results", "FlowReturn"),
    ("Raw argmax", "results_ft_fusion", "RawArgmax"),
    ("EMA + hysteresis", "results_ft_fusion", "EmaSchmitt"),
    ("FlowGated (wider grid)", "results_ft_fusion", "FlowGated"),
    ("EMA OR FlowReturn", "results_ft_fusion", "EmaOrFlow"),
]


def main():
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ys, labels = [], []
    for i, (lab, d, m) in enumerate(ROWS):
        M = json.load(open(os.path.join(d, "metrics.json")))
        f1 = M["heldout"][m]["event_f1"]
        lo, hi = M["ci95"][m]["event_f1"]
        y = len(ROWS) - i + (0.6 if i < 4 else 0)
        col = "#999999" if d == "results" else "#1f5fa6"
        ax.barh(y, f1, color=col, height=0.7)
        ax.errorbar(f1, y, xerr=[[f1 - lo], [hi - f1]], color="k", lw=0.8, capsize=2)
        ax.text(hi + 0.01, y, f"{f1:.2f}", va="center", fontsize=8)
        ys.append(y); labels.append(lab)
        print(f"{d:20s} {m:12s} F1 {f1:.3f} [{lo:.3f}, {hi:.3f}]")
    ax.set_yticks(ys); ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.05); ax.set_xlabel("held-out event F1 (95% CI over clips)")
    ax.text(1.04, len(ROWS) + 0.6 - 1.5, "original\nclassifier\n(AUC 0.63)", ha="right", va="center", color="#666666", fontsize=8)
    ax.text(1.04, 2.5, "fine-tuned\nclassifier\n(AUC 0.93)", ha="right", va="center", color="#1f5fa6", fontsize=8)
    ax.axhline(4.8, color="#cccccc", lw=0.6)
    fig.tight_layout()
    fig.savefig("results/summary.pdf"); fig.savefig("results/summary.png", dpi=160)


if __name__ == "__main__":
    main()
