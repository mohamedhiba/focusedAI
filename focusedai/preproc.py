# focusedai/preproc.py — frame preprocessing shared by the demo, live tools and offline evaluation.
# Moved unchanged from demo/app.py so every code path feeds the classifier identically.
import cv2
import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_FACE_CASCADE = None


def face_cascade() -> cv2.CascadeClassifier:
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        _FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _FACE_CASCADE


def crop_face_or_center(rgb, min_face=60, margin=0.30):
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade().detectMultiScale(gray, 1.1, 5, minSize=(min_face, min_face))
    if len(faces):
        x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        x1 = max(0, int(x - margin * fw)); y1 = max(0, int(y - margin * fh))
        x2 = min(w, int(x + fw + margin * fw)); y2 = min(h, int(y + fh + margin * fh))
        roi = rgb[y1:y2, x1:x2]
        if roi.size > 0:
            return roi
    return rgb


class SquarePad:
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        if w > h:
            pad = (0, (w - h) // 2, 0, (w - h) - (w - h) // 2)
        else:
            pad = ((h - w) // 2, 0, (h - w) - (h - w) // 2, 0)
        return ImageOps.expand(img, border=pad, fill=0)


def make_tfms(preproc="center"):
    ops = [transforms.ToPILImage()]
    if preproc == "square":
        ops += [SquarePad(), transforms.Resize((224, 224))]
    else:
        ops += [transforms.Resize(256), transforms.CenterCrop(224)]
    ops += [transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    return transforms.Compose(ops)


def apply_gamma(rgb, gamma):
    if gamma == 1.0:
        return rgb
    x = rgb.astype(np.float32) / 255.0
    x = np.clip(x, 1e-6, 1.0) ** gamma
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def softmax_np(z, axis=-1):
    z = z - np.max(z, axis=axis, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=axis, keepdims=True)
