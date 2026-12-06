import inspect

import numpy as np
import pytest
import torch

from focusedai.policies import AWAY, SCREEN, DemoBaseline, EmaSchmitt, FlowGated, RawArgmax
from focusedai.preproc import softmax_np

LABELS = ["distracted", "focused", "neutral"]
BIAS = np.array([0.10, 0.50, -0.40], dtype=np.float32)
TEMP = 0.6


def calibrate(logits):
    return softmax_np((logits + BIAS) / TEMP)


class FakeModel(torch.nn.Module):
    """Returns a preset sequence of logits, one per call, ignoring the image."""
    def __init__(self, seq):
        super().__init__()
        self.seq, self.i = seq, 0

    def forward(self, x):
        out = torch.tensor(self.seq[self.i], dtype=torch.float32)[None]
        self.i += 1
        return out


def demo_labels(logit_seq, **kw):
    from demo.app import make_pipeline
    fn = make_pipeline(FakeModel(logit_seq), torch.device("cpu"), LABELS,
                       policy=kw.get("policy", "argmax"), tau_f=0.45, tau_d=0.45, smooth=kw.get("smooth", 0.0),
                       temp=TEMP, bias_f=0.50, bias_d=0.10, bias_n=-0.40, crop_mode="none", preproc="center",
                       ensemble=False, gamma=1.0, min_face=60, margin=0.3, tie_eps=0.05, display_gap=0.04)
    last_label = inspect.getclosurevars(inspect.unwrap(fn)).nonlocals["last_label"]
    img = np.zeros((48, 64, 3), np.uint8)
    out = []
    for _ in logit_seq:
        fn(img)
        out.append(last_label[0])
    return out


@pytest.mark.parametrize("smooth,decision", [(0.0, "argmax"), (0.7, "argmax"), (0.5, "thresholds")])
def test_demo_port_matches_original_demo_code(smooth, decision):
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 1.5, size=(300, 3)).astype(np.float32)
    want = demo_labels(logits, smooth=smooth, policy=decision)
    pol = DemoBaseline(smooth=smooth, decision=decision, fix_hold=False, labels=LABELS)
    pol.reset()
    got = [pol.label3(p) for p in calibrate(logits)]
    assert got == want


def test_demo_hysteresis_gets_stuck_and_fix_hold_repairs_it():
    # focused with conf ~0.98, then clearly distracted forever
    probs = np.array([[0.01, 0.98, 0.01]] * 5 + [[0.97, 0.02, 0.01]] * 50)
    stuck = DemoBaseline(fix_hold=False, labels=LABELS).run(probs)
    fixed = DemoBaseline(fix_hold=True, labels=LABELS).run(probs)
    assert stuck[-1] == SCREEN            # the deployed demo never leaves "focused"
    assert fixed[-1] == AWAY


def test_ema_hand_example_from_guide():
    # p = 0.1,0.1,0.9,0.1,0.1,0.9,0.9,0.9,0.9 with s=0.7: q first exceeds 0.5 at frame 7
    p_away = [0.1, 0.1, 0.9, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9]
    probs = np.array([[x, 1 - x, 0.0] for x in p_away])
    st = EmaSchmitt(s=0.7, hi=0.5, lo=0.5, away_index=0).run(probs)
    assert list(st) == [0, 0, 0, 0, 0, 0, 1, 1, 1]


def still(n, face=1):
    return [dict(face=face, valid=1, dx=0.0, dy=0.0, mag=0.0) for _ in range(n)]


def test_flowgated_guide_step():
    # Guide worked example: q_prev=0.15, p=0.78. Moving -> away at once; still -> stays on-screen.
    probs = np.array([[0.15, 0.85, 0], [0.78, 0.22, 0]])
    kw = dict(s_slow=0.9, s_fast=0.3, hi=0.6, lo=0.4, mid_fast=0.5, tau_m=0.01, hold=0, use_lost=False, away_index=0)
    moving = still(1) + [dict(face=1, valid=1, dx=0.05, dy=0.0, mag=0.05)]
    assert list(FlowGated(**kw).run(probs, moving)) == [SCREEN, AWAY]
    assert list(FlowGated(**kw).run(probs, still(2))) == [SCREEN, SCREEN]
    # the baseline with s=0.7 also stays on-screen for this frame
    assert list(EmaSchmitt(s=0.7, hi=0.6, lo=0.4, away_index=0).run(probs)) == [SCREEN, SCREEN]


def test_flowgated_ignores_flicker_without_motion():
    p = np.array([[0.1, 0.9, 0]] * 20 + [[0.9, 0.1, 0]] * 4 + [[0.1, 0.9, 0]] * 20)
    fg = FlowGated(away_index=0, use_lost=False).run(p, still(len(p)))
    base = EmaSchmitt(s=0.7, hi=0.6, lo=0.4, away_index=0).run(p)
    assert fg.max() == SCREEN and base.max() == AWAY


def test_lost_face_counts_as_away():
    p = np.array([[0.1, 0.9, 0]] * 40)
    feats = still(10) + still(30, face=0)
    st = FlowGated(away_index=0, use_lost=True, lost_frames=6, p_lost=0.8).run(p, feats)
    assert st[:10].max() == SCREEN and st[-1] == AWAY


def test_raw_argmax():
    p = np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]])
    assert list(RawArgmax().run(p)) == [AWAY, SCREEN]
