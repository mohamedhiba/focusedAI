# focusedai/policies.py — temporal decision policies: per-frame probabilities (+ motion) -> on-screen / away.
#
# Every policy maps a whole clip at once:   states = policy.run(probs, feats)
#   probs : (N, C) calibrated class probabilities from FrameClassifier (frozen model)
#   feats : dict of (N,) arrays from FaceFlowTracker (only flow policies use it)
#   states: (N,) int8, 1 = away, 0 = on-screen
# Policies are causal: the decision at frame t only uses frames <= t, so they run live unchanged
# (call reset() and then step(...) once per frame).
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np

AWAY, SCREEN = 1, 0
LABELS = ["distracted", "focused", "neutral"]


class Policy:
    name = "policy"

    def params(self) -> dict:
        return asdict(self) if hasattr(self, "__dataclass_fields__") else {}

    def reset(self):
        pass

    def step(self, p: np.ndarray, f: Optional[dict] = None) -> int:
        raise NotImplementedError

    def run(self, probs: np.ndarray, feats=None) -> np.ndarray:
        """feats: dict of (N,) arrays, or the list of per-frame dicts from feats_to_rows (faster
        when the same clip is evaluated many times, e.g. in a grid search)."""
        self.reset()
        rows = feats_to_rows(feats) if isinstance(feats, dict) else feats
        out = np.zeros(len(probs), dtype=np.int8)
        for i in range(len(probs)):
            out[i] = self.step(probs[i], rows[i] if rows is not None else None)
        return out


def feats_to_rows(feats: Dict[str, np.ndarray]) -> List[dict]:
    keys = list(feats.keys())
    return [dict(zip(keys, vals)) for vals in zip(*(np.asarray(feats[k]).tolist() for k in keys))]


# ---------------------------------------------------------------- classifier-only policies

@dataclass
class RawArgmax(Policy):
    """Per-frame argmax of the calibrated probabilities. No temporal logic (lower bound)."""
    labels: List[str] = field(default_factory=lambda: list(LABELS))
    name = "RawArgmax"

    def step(self, p, f=None):
        return AWAY if self.labels[int(np.argmax(p))] == "distracted" else SCREEN


@dataclass
class DemoBaseline(Policy):
    """The existing demo logic (demo/app.py make_pipeline), ported unchanged after calibration:
    EMA over the 3-class probabilities -> argmax (or thresholds) with the neutral tie-break ->
    confidence-margin hysteresis (keep the old label unless new conf >= old conf + switch).

    fix_hold=False reproduces the demo exactly. In the demo, a held label keeps its *old*
    confidence forever, so once a label reaches conf > 1 - switch (0.95) it can never change.
    fix_hold=True updates the held label's confidence to its current probability (the intended
    behaviour) and is what we use as the baseline.
    """
    smooth: float = 0.0
    switch: float = 0.05
    tie_eps: float = 0.05
    decision: str = "argmax"          # or "thresholds"
    tau_f: float = 0.45
    tau_d: float = 0.45
    fix_hold: bool = True
    labels: List[str] = field(default_factory=lambda: list(LABELS))
    name = "DemoBaseline"

    def reset(self):
        self._ema = None
        self._label = None
        self._conf = 0.0

    def label3(self, p):
        if self.smooth > 0.0:
            self._ema = p if self._ema is None else self.smooth * self._ema + (1.0 - self.smooth) * p
            p = self._ema
        L = self.labels
        if self.decision == "argmax":
            order = np.argsort(p)
            top, second = int(order[-1]), int(order[-2])
            if L[top] == "neutral" and (p[top] - p[second]) < self.tie_eps:
                top = second
            label, conf = L[top], float(p[top])
        else:
            i_f, i_d, i_n = L.index("focused"), L.index("distracted"), L.index("neutral")
            pf, pd, pn = float(p[i_f]), float(p[i_d]), float(p[i_n])
            label, conf = "neutral", pn
            if pf >= self.tau_f and pf >= pd:
                label, conf = "focused", pf
            elif pd >= self.tau_d and pd > pf:
                label, conf = "distracted", pd
            order = np.argsort(p)
            top, second = int(order[-1]), int(order[-2])
            if label == "neutral" and (p[top] - p[second]) < self.tie_eps:
                label, conf = L[second], float(p[second])
        if self._label is not None and label != self._label and conf < self._conf + self.switch:
            label = self._label
            conf = float(p[L.index(label)]) if self.fix_hold else self._conf
        self._label, self._conf = label, conf
        return label

    def step(self, p, f=None):
        return AWAY if self.label3(p) == "distracted" else SCREEN


@dataclass
class EmaSchmitt(Policy):
    """Textbook binary smoothing: EMA of p(away) with two-threshold (Schmitt) hysteresis.
    FlowGated is exactly this policy plus motion gating, so the pair isolates what motion adds."""
    s: float = 0.7
    hi: float = 0.6
    lo: float = 0.4
    away_index: int = 0
    name = "EmaSchmitt"

    def reset(self):
        self._q = None
        self._state = SCREEN

    def step(self, p, f=None):
        x = float(p[self.away_index])
        self._q = x if self._q is None else self.s * self._q + (1.0 - self.s) * x
        if self._state == SCREEN and self._q > self.hi:
            self._state = AWAY
        elif self._state == AWAY and self._q < self.lo:
            self._state = SCREEN
        return self._state


# ---------------------------------------------------------------- motion helpers

class HeadDisplacement:
    """Head displacement since the last stable on-screen pose, integrated from per-frame median flow
    (in face widths). The anchor (D=0) is re-set only while the caller says the person is on-screen
    and the head has been still for `anchor_frames`; while away it keeps integrating, so a head that
    turned and stayed turned keeps a large |D|. `broken` marks that tracking had a gap since the
    anchor, so D is no longer trustworthy."""

    def __init__(self, still_thr: float, anchor_frames: int):
        self.still_thr, self.anchor_frames = still_thr, anchor_frames
        self.reset()

    def reset(self):
        self.dx = self.dy = 0.0
        self.still_run = 0
        self.broken = False

    @property
    def mag(self):
        return float(np.hypot(self.dx, self.dy))

    def update(self, f: dict, allow_anchor: bool):
        if f["valid"]:
            self.dx += float(f["dx"]); self.dy += float(f["dy"])
            self.still_run = self.still_run + 1 if f["mag"] < self.still_thr else 0
        else:
            self.broken = True
            self.still_run = 0
        if allow_anchor and self.still_run >= self.anchor_frames and f["face"]:
            self.dx = self.dy = 0.0
            self.broken = False


# ---------------------------------------------------------------- flow policies

@dataclass
class FlowOnly(Policy):
    """Ablation: decide from head motion alone, ignoring the classifier.
    Away when the head has moved more than tau_on face widths from its on-screen anchor, or the
    frontal face has been missing for lost_frames. Back when the face is visible again for
    back_frames and the head is back within tau_off of the anchor (or tracking broke while away)."""
    tau_on: float = 0.35
    tau_off: float = 0.15
    lost_frames: int = 6
    back_frames: int = 6
    still_thr: float = 0.004
    anchor_frames: int = 15
    name = "FlowOnly"

    def reset(self):
        self._state = SCREEN
        self._disp = HeadDisplacement(self.still_thr, self.anchor_frames)
        self._noface = 0
        self._face = 0

    def step(self, p, f):
        self._disp.update(f, allow_anchor=(self._state == SCREEN))
        self._noface = 0 if f["face"] else self._noface + 1
        self._face = self._face + 1 if f["face"] else 0
        lost = self._noface >= self.lost_frames
        if self._state == SCREEN:
            if lost or self._disp.mag > self.tau_on:
                self._state = AWAY
        else:
            if not lost and self._face >= self.back_frames and (self._disp.mag < self.tau_off or self._disp.broken):
                self._state = SCREEN
                self._disp.reset()
        return self._state


@dataclass
class FlowGated(Policy):
    """Proposed method: EmaSchmitt whose speed is gated by head motion.
    Gate open (head moved >= tau_m within the last `hold` frames): light smoothing s_fast and a
    single threshold mid_fast, so a real turn is accepted at once. Gate closed: heavy smoothing
    s_slow and a wide hi/lo gap, so classifier flicker cannot get through. Optional direct
    evidence: a missing face or a large displacement raises p(away) to p_lost / p_disp."""
    s_slow: float = 0.9
    s_fast: float = 0.3
    hi: float = 0.6
    lo: float = 0.4
    mid_fast: float = 0.5
    tau_m: float = 0.012          # face widths per frame (~0.36 face widths/s at 30 FPS)
    hold: int = 15                # frames the gate stays open after motion (classifier lags the turn)
    use_lost: bool = True
    lost_frames: int = 6
    p_lost: float = 0.8
    use_disp: bool = False
    tau_disp: float = 0.35
    p_disp: float = 0.8
    still_thr: float = 0.004
    anchor_frames: int = 15
    away_index: int = 0
    name = "FlowGated"

    def reset(self):
        self._q = None
        self._state = SCREEN
        self._since_motion = 10 ** 9
        self._noface = 0
        self._disp = HeadDisplacement(self.still_thr, self.anchor_frames)
        self.gate = False

    def step(self, p, f):
        x = float(p[self.away_index])
        self._disp.update(f, allow_anchor=(self._state == SCREEN))
        moving = bool(f["valid"]) and f["mag"] >= self.tau_m
        self._noface = 0 if f["face"] else self._noface + 1
        lost = self._noface >= self.lost_frames
        # A face that disappears is itself motion evidence (big turns usually lose the frontal face).
        self._since_motion = 0 if (moving or self._noface == 1) else self._since_motion + 1
        self.gate = self._since_motion <= self.hold
        if self.use_lost and lost:
            x = max(x, self.p_lost)
        if self.use_disp and not self._disp.broken and self._disp.mag > self.tau_disp:
            x = max(x, self.p_disp)
        s = self.s_fast if self.gate else self.s_slow
        self._q = x if self._q is None else s * self._q + (1.0 - s) * x
        hi, lo = (self.mid_fast, self.mid_fast) if self.gate else (self.hi, self.lo)
        if self._state == SCREEN and self._q > hi:
            self._state = AWAY
        elif self._state == AWAY and self._q < lo:
            self._state = SCREEN
            self._disp.reset()        # the pose we returned to is the new on-screen anchor
        return self._state


@dataclass
class FlowReturn(Policy):
    """Motion-only detector with direction-aware returns (no classifier).
    Away: the head moved more than tau_on face widths within the last `win` frames (a short burst,
    so small turns count and no still "anchor" is needed), or the frontal face is missing for
    lost_frames. With k_yaw > 0 the motion vector gets a third component, k_yaw times the affine
    horizontal-compression signal sxy, so a head rotation counts even when the face barely shifts.
    While away, displacement since the burst began is integrated; its peak along the
    outgoing direction is tracked. Back: after at least min_away frames, the head has come back so
    that the remaining displacement along that direction is below ret_frac x peak (or the face is
    visible again for back_frames after having been lost)."""
    win: int = 10
    tau_on: float = 0.05
    ret_frac: float = 0.5
    min_away: int = 5
    lost_frames: int = 6
    back_frames: int = 6
    k_yaw: float = 0.0            # weight of the affine yaw signal (sxy) as a third motion component
    name = "FlowReturn"

    def reset(self):
        self._state = SCREEN
        self._buf = []
        self._acc = np.zeros(3)
        self._dir = np.zeros(3)
        self._peak = 0.0
        self._n = 0
        self._noface = 0
        self._face = 0
        self._lost_away = False

    def step(self, p, f):
        d = (np.array([f["dx"], f["dy"], self.k_yaw * f.get("sxy", 0.0)], float) if f["valid"]
             else np.zeros(3))
        self._buf = (self._buf + [d])[-self.win:]
        self._noface = 0 if f["face"] else self._noface + 1
        self._face = self._face + 1 if f["face"] else 0
        lost = self._noface >= self.lost_frames
        if self._state == SCREEN:
            w = np.sum(self._buf, axis=0)
            if lost or np.linalg.norm(w) > self.tau_on:
                self._state, self._n = AWAY, 0
                self._acc = w.copy()
                self._peak = float(np.linalg.norm(w))
                self._dir = w / max(self._peak, 1e-9)
                self._lost_away = bool(lost)
        else:
            self._n += 1
            self._acc += d
            if lost:
                self._lost_away = True
            proj = float(self._acc @ self._dir)
            if proj > self._peak:
                self._peak = proj
            if self._n >= self.min_away:
                if self._lost_away:
                    if not lost and self._face >= self.back_frames:
                        self._state = SCREEN
                elif proj < self.ret_frac * self._peak:
                    self._state = SCREEN
            if self._state == SCREEN:
                self._buf = []
        return self._state


@dataclass
class EmaOrFlow(Policy):
    """Late fusion (follow-up with the fine-tuned classifier): EMA + hysteresis on p(away) and the
    motion-only FlowReturn detector run side by side; the output is away if EITHER says away. Motion can
    then catch look-aways the classifier misses (e.g. phone glances), at the cost of motion false alarms."""
    s: float = 0.8
    hi: float = 0.7
    lo: float = 0.4
    away_index: int = 0
    win: int = 10
    tau_on: float = 0.12
    ret_frac: float = 0.5
    min_away: int = 10
    lost_frames: int = 6
    back_frames: int = 6
    name = "EmaOrFlow"

    def reset(self):
        self._ema = EmaSchmitt(s=self.s, hi=self.hi, lo=self.lo, away_index=self.away_index)
        self._flow = FlowReturn(win=self.win, tau_on=self.tau_on, ret_frac=self.ret_frac, min_away=self.min_away,
                                lost_frames=self.lost_frames, back_frames=self.back_frames)
        self._ema.reset()
        self._flow.reset()

    def step(self, p, f):
        a = self._ema.step(p, f)
        b = self._flow.step(p, f)
        return AWAY if (a == AWAY or b == AWAY) else SCREEN


METHODS = {
    "RawArgmax": RawArgmax,
    "DemoBaseline": DemoBaseline,
    "EmaSchmitt": EmaSchmitt,
    "FlowOnly": FlowOnly,
    "FlowReturn": FlowReturn,
    "FlowGated": FlowGated,
    "EmaOrFlow": EmaOrFlow,
}


def make_policy(name: str, **params) -> Policy:
    return METHODS[name](**params)
