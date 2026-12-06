# focusedai/events.py — event-based evaluation of on-screen / away decisions.
#
# A transition is an event ("away" = on-screen -> away, "back" = away -> on-screen).
# Predicted events are matched one-to-one to ground-truth events of the same type within ±tol
# seconds (closest pairs first). Unmatched predictions are false switches; unmatched ground-truth
# events are missed transitions; latency = t_pred - t_true for matched pairs.
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

Event = Tuple[float, str]   # (time in seconds, "away" | "back")


def states_to_events(states: np.ndarray, t: np.ndarray, initial: int = 0) -> List[Event]:
    s = np.concatenate([[initial], np.asarray(states, dtype=np.int8)])
    idx = np.nonzero(np.diff(s))[0]
    return [(float(t[i]), "away" if s[i + 1] == 1 else "back") for i in idx]


def events_to_states(events: Sequence[Event], t: np.ndarray, initial: int = 0) -> np.ndarray:
    states = np.full(len(t), initial, dtype=np.int8)
    for time, kind in sorted(events):
        states[t >= time] = 1 if kind == "away" else 0
    return states


def match_events(gt: Sequence[Event], pred: Sequence[Event], tol: float):
    """Return (pairs, unmatched_gt_idx, unmatched_pred_idx); pairs = [(gi, pi, latency)]."""
    cands = []
    for gi, (tg, kg) in enumerate(gt):
        for pi, (tp, kp) in enumerate(pred):
            if kg == kp and abs(tp - tg) <= tol + 1e-9:
                cands.append((abs(tp - tg), gi, pi, tp - tg))
    cands.sort()
    used_g, used_p, pairs = set(), set(), []
    for _, gi, pi, lat in cands:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi); used_p.add(pi); pairs.append((gi, pi, lat))
    return (sorted(pairs),
            [i for i in range(len(gt)) if i not in used_g],
            [i for i in range(len(pred)) if i not in used_p])


@dataclass
class ClipScore:
    duration_s: float
    n_gt: int
    n_pred: int
    matched: int
    false_switches: int
    misses: int
    latencies: List[float] = field(default_factory=list)
    frame_correct: int = 0
    n_frames: int = 0
    # per ground-truth category bookkeeping (e.g. "turn", "eyes", "phone")
    missed_by_cat: Dict[str, int] = field(default_factory=dict)
    gt_by_cat: Dict[str, int] = field(default_factory=dict)
    fs_in_distractor: int = 0


def score_clip(gt: Sequence[Event], pred: Sequence[Event], tol: float, duration_s: float,
               gt_states=None, pred_states=None, gt_cats: Sequence[str] = None,
               distractors: Sequence[Tuple[float, float]] = ()) -> ClipScore:
    pairs, ug, up = match_events(gt, pred, tol)
    sc = ClipScore(duration_s=duration_s, n_gt=len(gt), n_pred=len(pred), matched=len(pairs),
                   false_switches=len(up), misses=len(ug), latencies=[lat for _, _, lat in pairs])
    if gt_states is not None and pred_states is not None:
        sc.frame_correct = int(np.sum(np.asarray(gt_states) == np.asarray(pred_states)))
        sc.n_frames = len(gt_states)
    if gt_cats is not None:
        for i, c in enumerate(gt_cats):
            sc.gt_by_cat[c] = sc.gt_by_cat.get(c, 0) + 1
            if i in ug:
                sc.missed_by_cat[c] = sc.missed_by_cat.get(c, 0) + 1
    for pi in up:
        tp = pred[pi][0]
        if any(a <= tp <= b for a, b in distractors):
            sc.fs_in_distractor += 1
    return sc


def aggregate(scores: Sequence[ClipScore]) -> Dict[str, float]:
    """Pool events over clips (micro-average)."""
    dur = sum(s.duration_s for s in scores)
    n_gt = sum(s.n_gt for s in scores); n_pred = sum(s.n_pred for s in scores)
    m = sum(s.matched for s in scores)
    fs = sum(s.false_switches for s in scores); miss = sum(s.misses for s in scores)
    lats = np.array([l for s in scores for l in s.latencies], dtype=float)
    prec = m / n_pred if n_pred else 0.0
    rec = m / n_gt if n_gt else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    nf = sum(s.n_frames for s in scores)
    out = dict(
        clips=len(scores), minutes=dur / 60.0, n_gt=n_gt, n_pred=n_pred, matched=m,
        false_switches=fs, fs_per_min=fs / (dur / 60.0) if dur else float("nan"),
        misses=miss, miss_rate=miss / n_gt if n_gt else float("nan"),
        event_precision=prec, event_recall=rec, event_f1=f1,
        latency_median=float(np.median(lats)) if len(lats) else float("nan"),
        latency_p90=float(np.percentile(lats, 90)) if len(lats) else float("nan"),
        latency_mean=float(np.mean(lats)) if len(lats) else float("nan"),
        frame_acc=sum(s.frame_correct for s in scores) / nf if nf else float("nan"),
        fs_in_distractor=sum(s.fs_in_distractor for s in scores),
    )
    cats = sorted({c for s in scores for c in s.gt_by_cat})
    for c in cats:
        g = sum(s.gt_by_cat.get(c, 0) for s in scores)
        out[f"miss_rate[{c}]"] = sum(s.missed_by_cat.get(c, 0) for s in scores) / g if g else float("nan")
    return out
