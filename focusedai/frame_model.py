# focusedai/frame_model.py — the frozen per-frame classifier: RGB frame -> calibrated class probabilities.
#
# Reproduces the demo's inference exactly: optional gamma, optional Haar face crop, center/square
# preprocessing, per-class logit bias, temperature, optional face/full ensemble.
# The network weights are never modified (the project keeps the classifier fixed).
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .model import load_model
from .preproc import apply_gamma, crop_face_or_center, make_tfms, softmax_np
from .utils import device_auto

DEFAULT_LABELS = ["distracted", "focused", "neutral"]
# Calibration used by the deployed demo (app.py).
DEMO_CALIBRATION = dict(temp=0.60, bias={"focused": 0.50, "distracted": 0.10, "neutral": -0.40})


def labels_from_ckpt(ckpt_path: str) -> List[str]:
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        idx_to_class = ckpt.get("idx_to_class")
        if isinstance(idx_to_class, dict):
            return [idx_to_class[i] for i in range(len(idx_to_class))]
    except Exception:
        pass
    return list(DEFAULT_LABELS)


class FrameClassifier:
    """Frozen MobileNetV3-Small classifier with the demo's calibration."""

    def __init__(self, ckpt: str, device: str = "auto", temp: float = DEMO_CALIBRATION["temp"],
                 bias: Optional[Dict[str, float]] = None, preproc: str = "center", crop: str = "none",
                 ensemble: bool = False, gamma: float = 1.0, min_face: int = 60, margin: float = 0.30):
        self.device = device_auto() if device == "auto" else torch.device(device)
        self.model = load_model(ckpt, device=self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.labels = labels_from_ckpt(ckpt)
        self.temp = temp
        bias = DEMO_CALIBRATION["bias"] if bias is None else bias
        self.bias = np.array([bias.get(l, 0.0) for l in self.labels], dtype=np.float32)
        self.tfms = make_tfms(preproc)
        self.crop, self.ensemble, self.gamma = crop, ensemble, gamma
        self.min_face, self.margin = min_face, margin

    @property
    def away_index(self) -> int:
        return self.labels.index("distracted")

    def _inputs(self, rgb: np.ndarray):
        rgb = apply_gamma(rgb, self.gamma)
        roi = crop_face_or_center(rgb, self.min_face, self.margin) if self.crop == "haar" else rgb
        xs = [self.tfms(roi)]
        if self.ensemble:
            xs.append(self.tfms(rgb))
        return xs

    @torch.no_grad()
    def logits_batch(self, rgbs: Sequence[np.ndarray]) -> np.ndarray:
        """Raw logits, shape (N, C) or (N, 2, C) with ensemble=True."""
        xs = [x for rgb in rgbs for x in self._inputs(rgb)]
        out = self.model(torch.stack(xs).to(self.device)).float().cpu().numpy()
        return out.reshape(len(rgbs), 2, -1) if self.ensemble else out

    def calibrate(self, logits: np.ndarray) -> np.ndarray:
        """Logits -> probabilities: softmax((logits + bias) / temp), ensemble 0.6*face + 0.4*full."""
        p = softmax_np((logits + self.bias) / max(self.temp, 1e-6))
        if self.ensemble:
            p = 0.6 * p[:, 0] + 0.4 * p[:, 1]
        return p

    def probs_batch(self, rgbs: Sequence[np.ndarray]) -> np.ndarray:
        return self.calibrate(self.logits_batch(rgbs))

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        return self.probs_batch([rgb])[0]
