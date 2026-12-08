# scripts/finetune_classifier.py — follow-up experiment: adapt the classifier to the webcam.
#
# The main study keeps the classifier frozen. This script tests the explanation given for its result
# (the classifier barely separates away from on-screen on this webcam): fine-tune MobileNetV3-Small on
# the hand-labelled clips with the SAME 4 clip folds as run_eval.py, so that every clip's
# probabilities come from a model that never saw that clip. Output: a cache directory identical to
# cache/ except for `probs`/`logits`, which run_eval.py can score with --cache.
#
#   python scripts/finetune_classifier.py --fold 0 --device cuda:0   (one process per fold)
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from focusedai.clips import list_clips  # noqa: E402
from focusedai.events import events_to_states  # noqa: E402
from focusedai.model import load_model  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def center_224(rgb):
    """Same geometry as the frozen model's 'center' preprocessing: shorter side 256, center crop 224."""
    h, w = rgb.shape[:2]
    s = 256.0 / min(h, w)
    r = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_LINEAR)
    y0, x0 = (r.shape[0] - 224) // 2, (r.shape[1] - 224) // 2
    return r[y0:y0 + 224, x0:x0 + 224]


def load_clip_frames(clip, n):
    cap = cv2.VideoCapture(clip.video)
    out = []
    while len(out) < n:
        ok, bgr = cap.read()
        if not ok:
            break
        out.append(center_224(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    return np.stack(out)


def augment(x):
    """x: uint8 (B,224,224,3) on device -> normalised float batch with light augmentation."""
    x = x.permute(0, 3, 1, 2).float() / 255.0
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(3), x)
    gain = 1.0 + 0.3 * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5)
    bias = 0.1 * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5)
    x = (x * gain + bias).clamp(0, 1)
    # random shift of up to 16 px (pad + crop)
    dx, dy = np.random.randint(-16, 17, 2)
    x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def normalise(x):
    x = x.permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds_json", default="results/metrics.json")
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="cache_ft")
    ap.add_argument("--ckpt", default="weights/best.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--stride", type=int, default=2, help="use every n-th training frame")
    ap.add_argument("--save", default="", help="save the fine-tuned checkpoint here")
    args = ap.parse_args()
    torch.manual_seed(args.fold % 1000)
    np.random.seed(args.fold % 1000)

    folds = json.load(open(args.folds_json))["folds"]
    test_ids = folds[args.fold] if args.fold >= 0 else []  # --fold -1: train on all clips (for the demo)
    clips = {c.clip_id: c for c in list_clips(args.clips, verified_only=True)}
    data = {}
    for cid, c in clips.items():
        z = np.load(os.path.join(args.cache, f"{cid}.npz"))
        t = z["t"]
        y = events_to_states(c.gt_events(), t, c.labels.get("initial", 0)).astype(np.int64)
        x = load_clip_frames(c, len(t))
        assert len(x) == len(t), (cid, len(x), len(t))
        data[cid] = (x, y, z)
    train_ids = [c for c in data if c not in test_ids]
    X = np.concatenate([data[c][0][::args.stride] for c in train_ids])
    Y = np.concatenate([data[c][1][::args.stride] for c in train_ids])
    labels = [str(l) for l in data[train_ids[0]][2]["labels"]]
    i_away, i_screen = labels.index("distracted"), labels.index("focused")
    print(f"fold {args.fold}: train {train_ids} ({len(X)} frames, {Y.mean():.2f} away), test {test_ids}", flush=True)

    dev = torch.device(args.device)
    model = load_model(args.ckpt, device=dev)
    for p in model.parameters():
        p.requires_grad_(True)
    # target class: away -> "distracted", on-screen -> "focused" (neutral is unused)
    target = torch.tensor([i_screen, i_away], device=dev)
    w = torch.zeros(len(labels), device=dev)
    w[i_away], w[i_screen] = 0.5 / max(Y.mean(), 1e-3), 0.5 / max(1 - Y.mean(), 1e-3)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(X) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    Xt = torch.from_numpy(X)
    Yt = torch.from_numpy(Y)
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for b in range(0, len(perm), args.batch):
            idx = perm[b:b + args.batch]
            xb = augment(Xt[idx].to(dev, non_blocking=True))
            yb = target[Yt[idx].to(dev)]
            loss = lossf(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
        print(f"fold {args.fold} epoch {ep + 1}/{args.epochs} loss {tot / len(Xt):.4f} ({time.time() - t0:.0f}s)", flush=True)

    model.eval()
    if args.save:
        ck = torch.load(args.ckpt, map_location="cpu")
        ck["model_state"] = {k: v.cpu() for k, v in model.state_dict().items()}
        ck["finetuned_on"] = "12 webcam clips of one subject (away=distracted, on-screen=focused)"
        torch.save(ck, args.save)
        print("saved", args.save, flush=True)
    os.makedirs(args.out, exist_ok=True)
    from sklearn.metrics import roc_auc_score
    for cid in test_ids:
        x, y, z = data[cid]
        lg = []
        with torch.no_grad():
            for b in range(0, len(x), 256):
                lg.append(model(normalise(torch.from_numpy(x[b:b + 256]).to(dev))).float().cpu().numpy())
        lg = np.concatenate(lg)
        # p(away) vs p(on-screen) from the two trained classes; neutral is not a target
        two = lg[:, [i_away, i_screen]]
        e = np.exp(two - two.max(1, keepdims=True))
        pa = e[:, 0] / e.sum(1)
        probs = np.zeros((len(pa), len(labels)), np.float32)
        probs[:, i_away], probs[:, i_screen] = pa, 1 - pa
        out = {k: z[k] for k in z.files}
        out["probs"], out["logits"] = probs, lg.astype(np.float32)
        np.savez(os.path.join(args.out, f"{cid}.npz"), **out)
        auc = roc_auc_score(y, pa) if 0 < y.mean() < 1 else float("nan")
        print(f"fold {args.fold} test {cid}: AUC {auc:.3f}", flush=True)
    print(f"fold {args.fold} done", flush=True)


if __name__ == "__main__":
    main()
