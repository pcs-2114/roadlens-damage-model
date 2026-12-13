#!/usr/bin/env python3
"""Run the RoadLens road-damage model (road.tflite) on images from the command line.

    python predict.py image1.jpg [image2.jpg ...] [--conf 0.3] [--save out_dir]

Prints each detection (label, confidence, box) and optionally saves annotated copies.
The model's raw head is [1, 4 + n_classes, 8400] (cx, cy, w, h in pixels, then class scores);
non-maximum suppression is applied here, the same way the Android app does it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:  # full TensorFlow also works
    from tensorflow.lite import Interpreter  # type: ignore

HERE = Path(__file__).resolve().parent
COLORS = ["#38bdf8", "#facc15", "#fb923c", "#ef4444"]


def letterbox(img: Image.Image, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = round(w * scale), round(h * scale)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    pad = ((size - nw) // 2, (size - nh) // 2)
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), pad)
    return np.asarray(canvas, dtype=np.float32)[None] / 255.0, scale, pad


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
    return inter / (area(box) + area(boxes) - inter + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.45) -> list[int]:
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]; keep.append(int(i))
        order = order[1:][iou(boxes[i], boxes[order[1:]]) < thr]
    return keep


class RoadDamageDetector:
    def __init__(self, model: Path = HERE / "road.tflite", labels: Path = HERE / "road.labels.json"):
        meta = json.loads(Path(labels).read_text())
        self.labels: list[str] = meta["labels"]
        self.default_conf: float = meta.get("conf", 0.3)
        self.interp = Interpreter(model_path=str(model))
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        shape = self.inp["shape"]
        self.nchw = int(shape[1]) == 3                                # export may be [1,3,H,W] or [1,H,W,3]
        self.size = int(shape[2] if self.nchw else shape[1])

    def detect(self, img: Image.Image, conf: float | None = None) -> list[dict]:
        conf = self.default_conf if conf is None else conf
        img = img.convert("RGB")
        x, scale, (px, py) = letterbox(img, self.size)
        if self.nchw:
            x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        pred = self.interp.get_tensor(self.out["index"])[0]          # [4 + C, N]
        if pred.shape[0] != 4 + len(self.labels):
            pred = pred.T
        boxes_cxcywh, cls_scores = pred[:4].T, pred[4:].T
        if boxes_cxcywh.max() <= 1.5:                                # normalised output -> pixels
            boxes_cxcywh = boxes_cxcywh * self.size
        cls = cls_scores.argmax(1); score = cls_scores.max(1)
        m = score >= conf
        if not m.any():
            return []
        b, cls, score = boxes_cxcywh[m], cls[m], score[m]
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        results = []
        for c in np.unique(cls):                                    # class-wise NMS
            idx = np.where(cls == c)[0]
            for k in nms(xyxy[idx], score[idx]):
                x1, y1, x2, y2 = xyxy[idx[k]]
                box = [(x1 - px) / scale, (y1 - py) / scale, (x2 - px) / scale, (y2 - py) / scale]
                box = [float(np.clip(v, 0, lim)) for v, lim in zip(box, [img.width, img.height] * 2)]
                results.append({"label": self.labels[int(c)], "confidence": round(float(score[idx[k]]), 3), "box": box})
        return sorted(results, key=lambda r: -r["confidence"])


def draw(img: Image.Image, dets: list[dict], labels: list[str]) -> Image.Image:
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    for det in dets:
        color = COLORS[labels.index(det["label"]) % len(COLORS)]
        d.rectangle(det["box"], outline=color, width=3)
        d.text((det["box"][0] + 4, det["box"][1] + 4), f"{det['label']} {det['confidence']:.2f}", fill=color)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--conf", type=float, help="confidence threshold (default from road.labels.json)")
    ap.add_argument("--save", type=Path, help="folder for annotated images")
    a = ap.parse_args(argv)
    det = RoadDamageDetector()
    if a.save:
        a.save.mkdir(parents=True, exist_ok=True)
    for p in a.images:
        img = Image.open(p)
        found = det.detect(img, a.conf)
        print(f"{p.name}: {len(found)} detection(s)")
        for r in found:
            print(f"   {r['label']:<20} {r['confidence']:.2f}  box={[round(v) for v in r['box']]}")
        if a.save:
            draw(img, found, det.labels).save(a.save / p.name)


if __name__ == "__main__":
    main()
