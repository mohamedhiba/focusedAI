# focusedai/flow.py — head-motion features from Lucas–Kanade optical flow on facial feature points.
#
# Per frame:
#   1. Haar frontal-face detection (on a downscaled copy, every frame: it doubles as the face-lost signal).
#   2. Shi–Tomasi corners (cv2.goodFeaturesToTrack) seeded inside the face box.
#   3. Pyramidal Lucas–Kanade (cv2.calcOpticalFlowPyrLK) from the previous frame, with a
#      forward–backward check; points that fail are dropped.
#   4. Re-seed when too few points survive or every `reseed_every` frames while a face is visible.
#   5. Summarise surviving point motions: median (dx, dy) divided by face width.
from dataclasses import dataclass, asdict
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .preproc import face_cascade

FEATURE_KEYS = ["face", "valid", "dx", "dy", "mag", "frac", "npts", "fw", "fx", "fy", "ms", "sxy", "rot"]


@dataclass
class FlowConfig:
    det_scale: float = 0.5          # Haar runs on a downscaled frame (speed)
    min_face: int = 60              # px, at full resolution
    max_corners: int = 80
    quality: float = 0.01
    min_distance: int = 5
    shrink: float = 0.15            # seed points inside the face box shrunk by this fraction per side
    win: int = 21                   # LK window (px)
    levels: int = 3                 # pyramid levels above the base image (maxLevel)
    fb_thresh: float = 1.0          # forward–backward error limit (px)
    min_points: int = 8             # fewer surviving points -> invalid frame / re-seed
    reseed_every: int = 15          # frames


Detector = Callable[[np.ndarray], Optional[Tuple[int, int, int, int]]]


def haar_detector(cfg: FlowConfig) -> Detector:
    casc = face_cascade()

    def detect(gray):
        s = cfg.det_scale
        small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else gray
        m = max(8, int(cfg.min_face * s))
        faces = casc.detectMultiScale(small, 1.1, 5, minSize=(m, m))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        return int(x / s), int(y / s), int(w / s), int(h / s)
    return detect


class FaceFlowTracker:
    """Call update(gray) once per frame, in order. Returns a dict with FEATURE_KEYS:
    face  1 if a frontal face was detected this frame
    valid 1 if >= min_points points were tracked from the previous frame with a good FB check
    dx,dy median point motion / face width (face widths per frame; +x right, +y down); 0 if not valid
    mag   sqrt(dx^2 + dy^2)
    frac  fraction of last frame's points that survived the FB check
    npts  number of points kept
    fw    face width used for normalisation (px; last known)
    fx,fy face-box centre / frame size (NaN when no face this frame)
    ms    processing time of this call (ms)
    sxy   log(horizontal scale / vertical scale) of an affine transform fitted (RANSAC) to the tracked
          points from the previous frame: negative while the face gets narrower (head yaw away),
          positive while it widens again; 0 if not valid
    rot   in-plane rotation of that affine transform (radians per frame); 0 if not valid
    """

    def __init__(self, cfg: Optional[FlowConfig] = None, detector: Optional[Detector] = None):
        self.cfg = cfg or FlowConfig()
        self.detect = detector or haar_detector(self.cfg)
        self.lk = dict(winSize=(self.cfg.win, self.cfg.win), maxLevel=self.cfg.levels,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.reset()

    def reset(self):
        self.prev = None
        self.pts = None              # (K, 1, 2) float32
        self.box = None              # last face box (x, y, w, h)
        self.fw = None
        self.since_seed = 0
        self.last_flow = None        # (old_pts, new_pts) of the last update, for drawing

    def _seed(self, gray, box):
        x, y, w, h = box
        s = self.cfg.shrink
        mask = np.zeros_like(gray)
        mask[int(y + s * h):int(y + (1 - s) * h), int(x + s * w):int(x + (1 - s) * w)] = 255
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=self.cfg.max_corners, qualityLevel=self.cfg.quality,
                                      minDistance=self.cfg.min_distance, mask=mask)
        self.pts = pts.astype(np.float32) if pts is not None else None
        self.since_seed = 0

    def update(self, gray: np.ndarray) -> Dict[str, float]:
        t0 = time.perf_counter()
        H, W = gray.shape[:2]
        box = self.detect(gray)
        if box is not None:
            self.box = box
            self.fw = float(box[2])
        out = dict(face=int(box is not None), valid=0, dx=0.0, dy=0.0, mag=0.0, frac=0.0, npts=0, sxy=0.0, rot=0.0,
                   fw=float(self.fw or 0.0),
                   fx=(box[0] + box[2] / 2) / W if box is not None else np.nan,
                   fy=(box[1] + box[3] / 2) / H if box is not None else np.nan)
        self.last_flow = None

        if self.prev is not None and self.pts is not None and len(self.pts) > 0 and self.fw:
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.pts, None, **self.lk)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, p1, None, **self.lk)
            fb = np.linalg.norm((self.pts - p0r).reshape(-1, 2), axis=1)
            good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < self.cfg.fb_thresh)
            n_good = int(good.sum())
            out["frac"] = n_good / len(self.pts)
            out["npts"] = n_good
            if n_good >= self.cfg.min_points:
                d = (p1 - self.pts).reshape(-1, 2)[good]
                dx, dy = np.median(d, axis=0) / self.fw
                out.update(valid=1, dx=float(dx), dy=float(dy), mag=float(np.hypot(dx, dy)))
                self.last_flow = (self.pts.reshape(-1, 2)[good], p1.reshape(-1, 2)[good])
                A, _ = cv2.estimateAffine2D(self.last_flow[0], self.last_flow[1], method=cv2.RANSAC,
                                            ransacReprojThreshold=1.0)
                if A is not None:
                    sx, sy = np.hypot(A[0, 0], A[1, 0]), np.hypot(A[0, 1], A[1, 1])
                    if sx > 0 and sy > 0:
                        out["sxy"] = float(np.log(sx / sy))
                    out["rot"] = float(np.arctan2(A[1, 0], A[0, 0]))
            self.pts = p1[good].reshape(-1, 1, 2) if n_good > 0 else None

        self.since_seed += 1
        n_have = 0 if self.pts is None else len(self.pts)
        if box is not None and (n_have < self.cfg.min_points * 2 or self.since_seed >= self.cfg.reseed_every):
            self._seed(gray, box)
        self.prev = gray
        out["ms"] = (time.perf_counter() - t0) * 1000.0
        return out


def track_frames(frames_gray, cfg: Optional[FlowConfig] = None, detector: Optional[Detector] = None):
    """Run the tracker over an iterable of grayscale frames -> dict of (N,) arrays."""
    tr = FaceFlowTracker(cfg, detector)
    rows = [tr.update(g) for g in frames_gray]
    return {k: np.array([r[k] for r in rows], dtype=np.float32) for k in FEATURE_KEYS}
