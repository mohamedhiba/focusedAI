import cv2
import numpy as np
import pytest

from focusedai.flow import FaceFlowTracker, FlowConfig, track_frames


def textured_frames(n, shift_per_frame, size=(240, 320), seed=0):
    """A random smooth texture translated by an exact sub-pixel amount each frame."""
    rng = np.random.default_rng(seed)
    big = cv2.GaussianBlur((rng.random((size[0] + 200, size[1] + 200)) * 255).astype(np.uint8), (0, 0), 2.0)
    frames = []
    for i in range(n):
        u, v = shift_per_frame[0] * i, shift_per_frame[1] * i
        M = np.float32([[1, 0, u - 100], [0, 1, v - 100]])
        frames.append(cv2.warpAffine(big, M, (size[1], size[0]), flags=cv2.INTER_LINEAR))
    return frames


BOX = (100, 60, 120, 120)   # fixed "face" box; fw = 120 px


@pytest.mark.parametrize("u,v", [(2.0, 0.0), (1.5, -1.0), (0.0, 3.0), (6.0, 0.0)])
def test_median_flow_recovers_known_motion(u, v):
    frames = textured_frames(12, (u, v))
    f = track_frames(frames, FlowConfig(), detector=lambda g: BOX)
    ok = f["valid"][1:] == 1
    assert ok.mean() > 0.9
    assert np.median(f["dx"][1:][ok]) * 120 == pytest.approx(u, abs=0.1)
    assert np.median(f["dy"][1:][ok]) * 120 == pytest.approx(v, abs=0.1)


def test_no_motion_gives_near_zero_flow():
    frames = textured_frames(10, (0.0, 0.0))
    f = track_frames(frames, FlowConfig(), detector=lambda g: BOX)
    assert np.abs(f["mag"][1:]).max() < 0.002


def test_face_lost_flag_and_invalid_without_points():
    frames = textured_frames(5, (1.0, 0.0))
    f = track_frames(frames, FlowConfig(), detector=lambda g: None)
    assert f["face"].max() == 0 and f["valid"].max() == 0


def test_forward_backward_rejects_inconsistent_frames():
    # an abrupt scene change: points cannot be tracked consistently -> frame marked invalid
    a = textured_frames(3, (1.0, 0.0), seed=1)
    b = textured_frames(3, (1.0, 0.0), seed=2)
    f = track_frames(a + b, FlowConfig(), detector=lambda g: BOX)
    assert f["valid"][3] == 0
