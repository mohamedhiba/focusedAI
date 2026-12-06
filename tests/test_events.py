import numpy as np
import pytest

from focusedai.events import aggregate, events_to_states, match_events, score_clip, states_to_events


def test_guide_example_scoring_one_clip():
    # Worked example "scoring one clip" in docs/focusedAI_CV_Project_Guide.pdf
    gt = [(2.0, "away"), (5.0, "back"), (9.0, "away"), (11.0, "back")]
    pred = [(2.4, "away"), (5.3, "back"), (7.1, "away"), (7.6, "back"), (9.9, "away"), (12.6, "back")]
    sc = score_clip(gt, pred, tol=1.0, duration_s=15.0)
    assert (sc.matched, sc.false_switches, sc.misses) == (3, 3, 1)
    agg = aggregate([sc])
    assert agg["fs_per_min"] == pytest.approx(12.0)
    assert agg["latency_median"] == pytest.approx(0.4)


def test_guide_practice_p6():
    gt = [(1.0, "away"), (4.0, "back")]
    pred = [(1.5, "away"), (2.2, "back"), (2.5, "away"), (4.8, "back")]
    sc = score_clip(gt, pred, tol=1.0, duration_s=6.0)
    assert (sc.false_switches, sc.misses) == (2, 0)
    assert np.median(sc.latencies) == pytest.approx(0.65)


def test_matching_is_one_to_one_and_type_aware():
    gt = [(1.0, "away")]
    pred = [(1.1, "back"), (1.2, "away"), (1.3, "away")]
    pairs, ug, up = match_events(gt, pred, 1.0)
    assert pairs == [(0, 1, pytest.approx(0.2))]
    assert up == [0, 2] and ug == []


def test_states_events_roundtrip():
    t = np.arange(10) / 10
    s = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0], dtype=np.int8)
    ev = states_to_events(s, t)
    assert ev == [(0.2, "away"), (0.5, "back"), (0.7, "away"), (0.9, "back")]
    assert (events_to_states(ev, t) == s).all()
