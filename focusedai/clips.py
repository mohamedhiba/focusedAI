# focusedai/clips.py — on-disk format for recorded, annotated clips.
#
# clips/<clip_id>/
#   video.mp4     the recording
#   frames.csv    frame,t            (t = seconds since recording start, one row per frame)
#   labels.json   {
#       "clip_id": str, "status": "prompted" | "verified", "initial": 0,
#       "events": [{"t": float, "frame": int, "type": "away"|"back", "cat": "turn"|"phone"|"eyes"|...}],
#       "distractors": [{"start": float, "end": float, "cat": "nod"|"lean"|"touch"|...}],
#       "prompts": [...], "meta": {...}}
# "prompted" labels come from the recorder's spoken cues (approximate); only "verified" labels,
# checked frame by frame in scripts/annotate.py, are used for the reported results.
import csv
import json
import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class Clip:
    clip_id: str
    root: str
    t: np.ndarray
    labels: dict

    @property
    def video(self) -> str:
        return os.path.join(self.root, "video.mp4")

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self.t) else 0.0

    @property
    def verified(self) -> bool:
        return self.labels.get("status") == "verified"

    def gt_events(self) -> List[Tuple[float, str]]:
        return [(float(e["t"]), e["type"]) for e in sorted(self.labels["events"], key=lambda e: e["t"])]

    def gt_cats(self) -> List[str]:
        return [e.get("cat", "turn") for e in sorted(self.labels["events"], key=lambda e: e["t"])]

    def distractors(self) -> List[Tuple[float, float]]:
        return [(d["start"], d["end"]) for d in self.labels.get("distractors", [])]


def read_timestamps(path: str) -> np.ndarray:
    with open(path) as f:
        return np.array([float(r["t"]) for r in csv.DictReader(f)], dtype=np.float64)


def write_timestamps(path: str, t) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t"])
        for i, ti in enumerate(t):
            w.writerow([i, f"{ti:.6f}"])


def load_labels(clip_dir: str) -> dict:
    with open(os.path.join(clip_dir, "labels.json")) as f:
        return json.load(f)


def save_labels(clip_dir: str, labels: dict) -> None:
    labels["events"] = sorted(labels["events"], key=lambda e: e["t"])
    tmp = os.path.join(clip_dir, "labels.json.tmp")
    with open(tmp, "w") as f:
        json.dump(labels, f, indent=2)
    os.replace(tmp, os.path.join(clip_dir, "labels.json"))


def load_clip(clip_dir: str) -> Clip:
    return Clip(clip_id=os.path.basename(os.path.normpath(clip_dir)), root=clip_dir,
                t=read_timestamps(os.path.join(clip_dir, "frames.csv")), labels=load_labels(clip_dir))


def list_clips(root: str = "clips", verified_only: bool = True) -> List[Clip]:
    out = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isfile(os.path.join(d, "labels.json")) and os.path.isfile(os.path.join(d, "frames.csv")):
            c = load_clip(d)
            if c.verified or not verified_only:
                out.append(c)
    return out
