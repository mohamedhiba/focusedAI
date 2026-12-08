# scripts/run_eval.py — compare all policies on the annotated clips.
#
#   python scripts/run_eval.py --cache cache --clips clips --out results
#
# Protocol (see PLAN.md):
#   * Every tunable method is tuned by exhaustive grid search with the same objective (event F1 at
#     ±tol s; ties -> lower median latency, then fewer false switches).
#   * K-fold cross-validation by clip: tune on K-1 folds, score the held-out fold; every clip is
#     scored exactly once by parameters that never saw it. Those held-out scores are the results.
#   * 95% bootstrap confidence intervals over clips, and paired bootstrap for FlowGated vs EmaSchmitt.
#   * Trade-off curves, timelines and per-category miss rates use parameters tuned on all clips
#     (descriptive figures, labelled as such). The all-clip parameters go to best_params.json for
#     the live demo.
import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusedai.clips import list_clips  # noqa: E402
from focusedai.events import aggregate, events_to_states, score_clip, states_to_events  # noqa: E402
from focusedai.flow import FEATURE_KEYS  # noqa: E402
from focusedai.policies import feats_to_rows, make_policy  # noqa: E402

# ------------------------------------------------------------------ methods and grids

def grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*(axes[k] for k in keys))]


def method_grids(away_index: int, labels, wide_gated: bool = False):
    G = {
        "RawArgmax": [dict(labels=labels)],
        "DemoAsDeployed": [dict(labels=labels, smooth=0.0, switch=0.05, fix_hold=False)],
        "DemoBaseline": grid(labels=[labels], smooth=[0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95],
                             switch=[0.0, 0.05, 0.1, 0.2, 0.3], fix_hold=[True]),
        "EmaSchmitt": [g for g in grid(away_index=[away_index], s=[0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95],
                                       hi=[0.5, 0.6, 0.7, 0.8], lo=[0.2, 0.3, 0.4, 0.5]) if g["lo"] <= g["hi"]],
        "FlowOnly": grid(tau_on=[0.1, 0.15, 0.25, 0.35, 0.5], tau_off=[0.05, 0.1, 0.15],
                         lost_frames=[3, 6, 10], back_frames=[3, 6, 10]),
        "FlowReturn": grid(win=[5, 10, 15], tau_on=[0.03, 0.05, 0.08, 0.12], ret_frac=[0.3, 0.5, 0.7],
                           min_away=[0, 5, 10], lost_frames=[3, 6], back_frames=[3, 6], k_yaw=[0.0]),
        "FlowReturnYaw": grid(win=[5, 10, 15], tau_on=[0.03, 0.05, 0.08, 0.12], ret_frac=[0.3, 0.5, 0.7],
                              min_away=[0, 5, 10], lost_frames=[6], back_frames=[6], k_yaw=[0.5, 1.0, 2.0, 4.0]),
        "FlowGated": [g for g in grid(away_index=[away_index], s_slow=[0.85, 0.9, 0.95], s_fast=[0.0, 0.3, 0.5],
                                      hi=[0.6, 0.7], lo=[0.3, 0.4], mid_fast=[0.5],
                                      tau_m=[0.006, 0.01, 0.015, 0.025], hold=[8, 15, 30],
                                      use_lost=[True, False], use_disp=[False, True], tau_disp=[0.2]) if g["lo"] <= g["hi"]],
    }
    G["EmaOrFlow"] = grid(away_index=[away_index], s=[0.7, 0.8, 0.9], hi=[0.6, 0.7, 0.8], lo=[0.3, 0.4],
                          win=[10], tau_on=[0.08, 0.12, 0.16, 0.2, 0.25], ret_frac=[0.5], min_away=[5, 10],
                          lost_frames=[6, 10], back_frames=[6])
    if wide_gated:  # wider grid for the fine-tuned classifier: includes EMA-like settings and a rarely-open gate
        G["FlowGated"] = [g for g in grid(away_index=[away_index], s_slow=[0.7, 0.8, 0.85, 0.9, 0.95],
                                          s_fast=[0.3, 0.5, 0.6, 0.7], hi=[0.6, 0.7, 0.8], lo=[0.3, 0.4],
                                          mid_fast=[0.5, 0.6], tau_m=[0.01, 0.015, 0.025, 0.04, 0.06, 0.1],
                                          hold=[4, 8, 15], use_lost=[True, False], use_disp=[False],
                                          tau_disp=[0.2]) if g["lo"] <= g["hi"]]
    return G


POLICY_CLASS = {"DemoAsDeployed": "DemoBaseline", "FlowReturnYaw": "FlowReturn"}
DISPLAY = {
    "RawArgmax": "Raw argmax", "DemoAsDeployed": "Demo (as deployed)", "DemoBaseline": "Demo logic (tuned)",
    "EmaSchmitt": "EMA + hysteresis", "FlowOnly": "Flow only", "FlowReturn": "FlowReturn (motion only)", "FlowReturnYaw": "FlowReturn + yaw", "FlowGated": "FlowGated (ours)",
    "EmaOrFlow": "EMA OR FlowReturn",
}
ORDER = ["RawArgmax", "DemoAsDeployed", "DemoBaseline", "EmaSchmitt", "FlowOnly", "FlowReturn", "FlowReturnYaw", "FlowGated"]

# ------------------------------------------------------------------ data (module globals for worker processes)

DATA = {}


def load_data(clips_dir, cache_dir):
    data = {}
    for c in list_clips(clips_dir, verified_only=True):
        p = os.path.join(cache_dir, f"{c.clip_id}.npz")
        if not os.path.exists(p):
            print(f"warning: {c.clip_id} has no cache file, skipped (run extract_features.py)")
            continue
        z = np.load(p)
        t = z["t"]
        feats = {k: z[k] for k in FEATURE_KEYS}
        gt_events = c.gt_events()
        data[c.clip_id] = dict(
            t=t, probs=z["probs"], rows=feats_to_rows(feats), feats=feats, labels=[str(x) for x in z["labels"]],
            gt=gt_events, gt_cats=c.gt_cats(), distractors=c.distractors(),
            gt_states=events_to_states(gt_events, t, c.labels.get("initial", 0)),
            duration=float(t[-1] - t[0]), clf_ms=float(z["clf_ms_per_frame"]),
        )
    return data


def _init_worker(clips_dir, cache_dir):
    DATA.update(load_data(clips_dir, cache_dir))


def run_method(method, params, clip_id):
    d = DATA[clip_id]
    pol = make_policy(POLICY_CLASS.get(method, method), **params)
    return pol.run(d["probs"], d["rows"])


def score(method, params, clip_ids, tol):
    scores = []
    for cid in clip_ids:
        d = DATA[cid]
        st = run_method(method, params, cid)
        scores.append(score_clip(d["gt"], states_to_events(st, d["t"]), tol, d["duration"],
                                 d["gt_states"], st, d["gt_cats"], d["distractors"]))
    return scores


def objective(agg):
    lat = agg["latency_median"]
    return (agg["event_f1"], -(lat if np.isfinite(lat) else 9.9), -agg["fs_per_min"])


def _eval_point(args):
    method, params, clip_ids, tol = args
    return aggregate(score(method, params, clip_ids, tol))


def tune(pool, method, grid_pts, clip_ids, tol):
    if len(grid_pts) == 1:
        return grid_pts[0]
    jobs = [(method, g, clip_ids, tol) for g in grid_pts]
    aggs = list(pool.map(_eval_point, jobs, chunksize=max(1, len(jobs) // 64)))
    best = max(range(len(aggs)), key=lambda i: objective(aggs[i]))
    return grid_pts[best]


# ------------------------------------------------------------------ statistics

def bootstrap_ci(per_clip, stat_fn, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    ids = list(per_clip)
    vals = []
    for _ in range(n_boot):
        sample = [per_clip[ids[i]] for i in rng.integers(0, len(ids), len(ids))]
        v = stat_fn(sample)
        if np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def paired_bootstrap(a, b, key, n_boot=2000, seed=0):
    """CI of aggregate(b)[key] - aggregate(a)[key], resampling clips jointly."""
    rng = np.random.default_rng(seed)
    ids = list(a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(ids), len(ids))
        da = aggregate([a[ids[i]] for i in idx])[key]
        db = aggregate([b[ids[i]] for i in idx])[key]
        if np.isfinite(da) and np.isfinite(db):
            diffs.append(db - da)
    diffs = np.array(diffs)
    return dict(mean=float(diffs.mean()), lo=float(np.percentile(diffs, 2.5)), hi=float(np.percentile(diffs, 97.5)),
                p_le_0=float((diffs <= 0).mean()), p_ge_0=float((diffs >= 0).mean()))


# ------------------------------------------------------------------ figures

def make_figures(out, methods_params, clip_ids, tol, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"RawArgmax": "#999999", "DemoAsDeployed": "#c9a227", "DemoBaseline": "#8c6bb1",
              "EmaSchmitt": "#1f5fa6", "FlowOnly": "#d2781e", "FlowReturn": "#c0392b", "FlowReturnYaw": "#7b2d8b", "FlowGated": "#1e8c5a", "EmaOrFlow": "#555555"}

    # trade-off curves
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for m, pts in curves.items():
        xs = [p["latency_median"] for p in pts]; ys = [p["fs_per_min"] for p in pts]
        ax.plot(xs, ys, "-o", ms=3, color=colors[m], label=DISPLAY[m])
    ax.set_xlabel("median response latency (s)"); ax.set_ylabel("false switches per minute")
    ax.legend(frameon=False, fontsize=8); ax.set_ylim(bottom=0)
    fig.tight_layout(); fig.savefig(os.path.join(out, "tradeoff.pdf")); fig.savefig(os.path.join(out, "tradeoff.png"), dpi=160)
    plt.close(fig)

    # timelines: the clips with the most ground-truth events
    show = sorted(clip_ids, key=lambda c: -len(DATA[c]["gt"]))[:3]
    for cid in show:
        d = DATA[cid]; t = d["t"] - d["t"][0]
        ai = d["labels"].index("distracted")
        fig, axs = plt.subplots(3, 1, figsize=(7.5, 4.8), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.4, 1.9]))
        axs[0].plot(t, d["feats"]["mag"], color="#d2781e", lw=0.8)
        axs[0].axhline(methods_params["FlowGated"]["tau_m"], ls="--", color="k", lw=0.6)
        axs[0].set_ylabel("motion\n(fw/frame)")
        lost = d["feats"]["face"] < 0.5
        axs[0].fill_between(t, 0, axs[0].get_ylim()[1], where=lost, color="k", alpha=0.08, step="mid", lw=0)
        axs[1].plot(t, d["probs"][:, ai], color="#888888", lw=0.6)
        axs[1].fill_between(t, 0, 1, where=d["gt_states"] == 1, color="#c83c3c", alpha=0.12, step="mid", lw=0)
        axs[1].set_ylim(0, 1); axs[1].set_ylabel("p(away)")
        rows = ["GT"] + [m for m in ["RawArgmax", "EmaSchmitt", "FlowGated", "FlowReturn"] if m in methods_params]
        for k, m in enumerate(rows):
            st = d["gt_states"] if m == "GT" else run_method(m, methods_params[m], cid)
            y0 = len(rows) - 1 - k
            axs[2].fill_between(t, y0, y0 + 0.7 * st, step="post", color="k" if m == "GT" else colors[m], lw=0)
        axs[2].set_yticks([len(rows) - 1 - k + 0.35 for k in range(len(rows))])
        axs[2].set_yticklabels(["truth"] + [DISPLAY[m] for m in rows[1:]], fontsize=8)
        axs[2].set_xlabel("time (s)")
        fig.suptitle(f"clip {cid}", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"timeline_{cid}.pdf")); fig.savefig(os.path.join(out, f"timeline_{cid}.png"), dpi=160)
        plt.close(fig)
    return show


# ------------------------------------------------------------------ tables

def fmt(v, nd=2):
    return "--" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def write_tables(out, results, ci):
    md = ["| Method | False switches / min | Missed | Miss rate | Event F1 | Median latency (s) | p90 latency (s) | Frame acc. |",
          "|---|---|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
           r"Method & FS/min & Miss rate & Event F1 & Lat.\ median (s) & Lat.\ p90 (s) & Frame acc. \\", r"\midrule"]
    for m in ORDER:
        if m not in results:
            continue
        a = results[m]
        c = ci.get(m, {})
        md.append(f"| {DISPLAY[m]} | {fmt(a['fs_per_min'])} [{fmt(c.get('fs_per_min', (np.nan,))[0])}, {fmt(c.get('fs_per_min', (0, np.nan))[1])}] "
                  f"| {a['misses']}/{a['n_gt']} | {fmt(a['miss_rate'])} | {fmt(a['event_f1'])} | {fmt(a['latency_median'])} "
                  f"| {fmt(a['latency_p90'])} | {fmt(a['frame_acc'])} |")
        tex.append(f"{DISPLAY[m]} & {fmt(a['fs_per_min'])} & {fmt(a['miss_rate'])} & {fmt(a['event_f1'])} & "
                   f"{fmt(a['latency_median'])} & {fmt(a['latency_p90'])} & {fmt(a['frame_acc'])} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "table.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(out, "table.tex"), "w").write("\n".join(tex) + "\n")
    return "\n".join(md)


def write_category_table(out, results):
    cats = sorted({k[10:-1] for a in results.values() for k in a if k.startswith("miss_rate[")})
    tex = [r"\begin{tabular}{l" + "r" * (len(cats) + 1) + "}", r"\toprule",
           "Method & " + " & ".join(f"miss rate: {c}" for c in cats) + r" & FS in distractors \\", r"\midrule"]
    for m in ORDER:
        if m in results:
            a = results[m]
            tex.append(DISPLAY[m] + " & " + " & ".join(fmt(a.get(f"miss_rate[{c}]")) for c in cats)
                       + f" & {a['fs_in_distractor']} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "category.tex"), "w").write("\n".join(tex) + "\n")


def write_numbers(out, results, paired, meta, paired2=None, paired3=None):
    """LaTeX macros so the report quotes numbers straight from the results."""
    def cs(s):  # LaTeX command names may only contain letters
        s = s.replace("90", "ninety")
        return "".join(ch for ch in s if ch.isalpha())

    def name(m, k):
        return "\\newcommand{\\" + cs("r" + m + k) + "}"
    lines = []
    for m, a in results.items():
        for k in ["fs_per_min", "miss_rate", "event_f1", "latency_median", "latency_p90", "frame_acc"]:
            lines.append(f"{name(m, k.replace('_', ''))}{{{fmt(a[k])}}}")
        lines.append(f"{name(m, 'misses')}{{{a['misses']}}}")
        lines.append(f"{name(m, 'ngt')}{{{a['n_gt']}}}")
    for prefix, pp in [("pd", paired), ("pr", paired2 or {}), ("py", paired3 or {})]:
        for k, v in pp.items():
            kk = cs(k)
            lines.append(f"\\newcommand{{\\{prefix}{kk}}}{{{fmt(v['mean'])}}}")
            lines.append(f"\\newcommand{{\\{prefix}{kk}lo}}{{{fmt(v['lo'])}}}")
            lines.append(f"\\newcommand{{\\{prefix}{kk}hi}}{{{fmt(v['hi'])}}}")
    for k, v in meta.items():
        lines.append(f"\\newcommand{{\\meta{cs(k)}}}{{{v}}}")
    open(os.path.join(out, "numbers.tex"), "w").write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tol", type=float, default=1.0, help="event matching tolerance (s)")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--methods", default=",".join(ORDER))
    ap.add_argument("--wide_gated", action="store_true", help="wider FlowGated grid (fine-tuned classifier)")
    args = ap.parse_args()

    DATA.update(load_data(args.clips, args.cache))
    if len(DATA) < 2:
        sys.exit("Need at least 2 verified, cached clips.")
    os.makedirs(args.out, exist_ok=True)
    ids = sorted(DATA)
    labels = DATA[ids[0]]["labels"]
    grids = method_grids(labels.index("distracted"), labels, args.wide_gated)
    methods = [m for m in args.methods.split(",") if m in grids]
    K = max(2, min(args.folds, len(ids)))
    rng = np.random.default_rng(args.seed)
    perm = [ids[i] for i in rng.permutation(len(ids))]
    folds = [perm[k::K] for k in range(K)]
    print(f"{len(ids)} clips, {sum(len(DATA[c]['gt']) for c in ids)} labelled events, "
          f"{sum(DATA[c]['duration'] for c in ids) / 60:.1f} min, {K}-fold CV, tol ±{args.tol}s")

    heldout = {m: {} for m in methods}          # method -> clip -> ClipScore
    fold_params = {m: [] for m in methods}
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.clips, args.cache)) as pool:
        for k, test_ids in enumerate(folds):
            train_ids = [c for c in ids if c not in test_ids]
            for m in methods:
                best = tune(pool, m, grids[m], train_ids, args.tol)
                fold_params[m].append({kk: v for kk, v in best.items() if kk != "labels"})
                for cid, sc in zip(test_ids, score(m, best, test_ids, args.tol)):
                    heldout[m][cid] = sc
            print(f"fold {k + 1}/{K} done")
        all_params = {m: tune(pool, m, grids[m], ids, args.tol) for m in methods}

        # trade-off curves: sweep the main smoothing knob around the all-clip optimum
        sweeps = {"EmaSchmitt": ("s", [0.0, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97]),
                  "DemoBaseline": ("smooth", [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.97]),
                  "FlowGated": ("s_slow", [0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98]),
                  "FlowReturn": ("tau_on", [0.03, 0.05, 0.08, 0.1, 0.12, 0.16, 0.2, 0.25])}
        curves = {}
        for m, (knob, vals) in sweeps.items():
            if m in all_params:
                jobs = [(m, {**all_params[m], knob: v}, ids, args.tol) for v in vals]
                curves[m] = list(pool.map(_eval_point, jobs))

    results = {m: aggregate(list(heldout[m].values())) for m in methods}
    ci = {m: {k: bootstrap_ci(heldout[m], lambda s, k=k: aggregate(s)[k]) for k in ["fs_per_min", "miss_rate", "event_f1", "latency_median"]}
          for m in methods}
    paired = {}
    if "EmaSchmitt" in heldout and "FlowGated" in heldout:
        for key in ["fs_per_min", "miss_rate", "event_f1", "latency_median"]:
            paired[key] = paired_bootstrap(heldout["EmaSchmitt"], heldout["FlowGated"], key)
    paired2 = {}
    if "FlowOnly" in heldout and "FlowReturn" in heldout:
        for key in ["fs_per_min", "miss_rate", "event_f1", "latency_median"]:
            paired2[key] = paired_bootstrap(heldout["FlowOnly"], heldout["FlowReturn"], key)
    paired3 = {}
    if "FlowReturn" in heldout and "FlowReturnYaw" in heldout:
        for key in ["fs_per_min", "miss_rate", "event_f1", "latency_median"]:
            paired3[key] = paired_bootstrap(heldout["FlowReturn"], heldout["FlowReturnYaw"], key)

    # does the frozen classifier separate away from on-screen at all on this webcam?
    from sklearn.metrics import roc_auc_score
    y = np.concatenate([DATA[c]["gt_states"] for c in ids])
    p = np.concatenate([DATA[c]["probs"][:, labels.index("distracted")] for c in ids])
    diag = dict(frame_auc=float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan"),
                p_away_when_away=float(p[y == 1].mean()) if y.any() else float("nan"),
                p_away_when_screen=float(p[y == 0].mean()),
                away_fraction=float(y.mean()),
                face_detect_rate=float(np.mean(np.concatenate([DATA[c]["feats"]["face"] for c in ids]))),
                flow_valid_rate=float(np.mean(np.concatenate([DATA[c]["feats"]["valid"] for c in ids]))),
                flow_ms_mean=float(np.mean(np.concatenate([DATA[c]["feats"]["ms"] for c in ids]))),
                flow_ms_p95=float(np.percentile(np.concatenate([DATA[c]["feats"]["ms"] for c in ids]), 95)),
                clf_ms_per_frame_batched=float(np.mean([DATA[c]["clf_ms"] for c in ids])))

    shown = make_figures(args.out, all_params, ids, args.tol, curves)
    table = write_tables(args.out, results, ci)
    meta = dict(nclips=len(ids), nevents=sum(len(DATA[c]["gt"]) for c in ids),
                minutes=f"{sum(DATA[c]['duration'] for c in ids) / 60:.1f}", folds=K, tol=args.tol,
                auc=fmt(diag["frame_auc"]), flowms=fmt(diag["flow_ms_mean"], 1), flowmsp=fmt(diag["flow_ms_p95"], 1),
                facerate=fmt(100 * diag["face_detect_rate"], 0), validrate=fmt(100 * diag["flow_valid_rate"], 0))
    meta.update(clfms=fmt(diag["clf_ms_per_frame_batched"], 1), pawayaway=fmt(diag["p_away_when_away"]),
                pawayscreen=fmt(diag["p_away_when_screen"]), awayfrac=fmt(100 * diag["away_fraction"], 0),
                timelinea=shown[0], timelineb=shown[min(1, len(shown) - 1)])
    write_numbers(args.out, results, paired, meta, paired2, paired3)
    write_category_table(args.out, results)
    clean = lambda d: {k: v for k, v in d.items() if k != "labels"}
    json.dump({"heldout": results, "ci95": ci, "paired_FlowGated_minus_EmaSchmitt": paired,
               "fold_params": fold_params, "params_all_clips": {m: clean(p) for m, p in all_params.items()},
               "diagnostics": diag, "folds": folds, "tol": args.tol, "timeline_clips": shown,
               "tradeoff": curves},
              open(os.path.join(args.out, "metrics.json"), "w"), indent=2, default=float)
    json.dump({m: clean(p) for m, p in all_params.items()}, open(os.path.join(args.out, "best_params.json"), "w"), indent=2)

    print("\nHeld-out results (each clip scored by parameters tuned without it):\n")
    print(table)
    print("\nClassifier diagnostics:", json.dumps(diag, indent=1))
    for k, v in paired3.items():
        print(f"FlowReturnYaw - FlowReturn {k}: {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    for k, v in paired2.items():
        print(f"FlowReturn - FlowOnly {k}: {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    if paired:
        print("\nFlowGated - EmaSchmitt (paired bootstrap 95% CI):")
        for k, v in paired.items():
            print(f"  {k:15s} {v['mean']:+.3f}  [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    print(f"\nWrote {args.out}/: metrics.json table.md table.tex numbers.tex best_params.json tradeoff.pdf timeline_*.pdf")


if __name__ == "__main__":
    main()
