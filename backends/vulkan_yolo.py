#!/usr/bin/env python3
"""
Vulkan inference backend for Bipod (experimental)

Work in progress, not usable yet.

This backend aims to run YOLO models through Tencent's ncnn inference
framework with Vulkan GPU acceleration. Vulkan support depends on the
installed GPU driver and the ncnn build.

Python environment: 3.11

py -3.11 -m venv bipod-vulkan
bipod-vulkan\Scripts\activate.bat
python --version
python -m pip install --upgrade pip
python -m pip install ncnn-vulkan
pip install numpy opencv-python supervision PyYAML

python -m pip install ultralytics
python -m pip install pnnx==20260526
from ultralytics import YOLO
model = YOLO("yolo26s.pt")
model.export(format="ncnn")

python bipod-live.py --backend vulkan --model=./yolo26s_ncnn_model
python bipod-video.py --backend vulkan --model=./yolo26s_ncnn_model
python bipod-image.py --backend vulkan --model=./yolo26s_ncnn_model

"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv

from .base import ImageDetector

COCO_80_CLASSES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


def _letterbox_bgr(
    img_bgr: np.ndarray,
    target_w: int,
    target_h: int,
    pad_val: int = 114,
) -> tuple[np.ndarray, float, float, float]:
    orig_h, orig_w = img_bgr.shape[:2]
    scale = min(target_w / max(1, orig_w), target_h / max(1, orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2

    canvas = np.full((target_h, target_w, 3), pad_val, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, float(pad_x), float(pad_y)


class VulkanYoloBackend(ImageDetector):
    """
    Prototype Vulkan backend adapter matching Bipod's ImageDetector contract.
    Designed for Radeon RX 580 across Linux (Mesa/RADV) and Windows.
    """

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        gpu_index: int = 0,
        class_names: list[str] | None = None,
        use_fp16: bool = True,
    ) -> None:
        self.model_path = str(model_path)
        self.input_w = int(input_size)
        self.input_h = int(input_size)
        self.gpu_index = int(gpu_index)
        self.use_fp16 = bool(use_fp16)
        self.class_names = (
            list(class_names) if class_names is not None else list(COCO_80_CLASSES)
        )
        self._ctx: Any = None
        self._load_runtime()

    def _load_runtime(self) -> None:
        """
        Lazy-initialize Vulkan device/pipeline and load model weights.
        Swap this body for your chosen Vulkan runtime (e.g. ncnn Vulkan or custom loader).
        """
        path = Path(self.model_path)
        if not path.exists():
            raise FileNotFoundError(f"Vulkan model artifact not found: {self.model_path}")

        # Example placeholder: import your Vulkan binding here so non-Vulkan hosts
        # can still import this module without errors.
        self._ctx = {"model_path": str(path), "gpu_index": self.gpu_index}

    def _preprocess(self, img_bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        canvas, scale, pad_x, pad_y = _letterbox_bgr(img_bgr, self.input_w, self.input_h)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.use_fp16:
            rgb = rgb.astype(np.float16)
        nchw = np.transpose(rgb, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(nchw), scale, pad_x, pad_y

    def _forward_vulkan(self, tensor_nchw: np.ndarray) -> np.ndarray:
        """
        Execute Vulkan inference and return raw predictions.
        Expected shapes:
          - End-to-end YOLO26: [1, N, 6] or [N, 6] -> (x1, y1, x2, y2, score, cls)
          - Standard YOLO head: [1, 4 + C, N] or [4 + C, N] -> (cx, cy, w, h, cls_scores...)
        """
        raise NotImplementedError("Connect _forward_vulkan to your Vulkan runtime")

    def _decode(
        self,
        raw_out: Any,
        conf_thresh: float,
        scale: float,
        pad_x: float,
        pad_y: float,
        orig_w: int,
        orig_h: int,
    ) -> sv.Detections:
        pred = np.asarray(raw_out, dtype=np.float32)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.size == 0:
            return sv.Detections.empty()

        boxes: list[list[float]] = []
        scores: list[float] = []
        cids: list[int] = []

        if pred.ndim == 2 and pred.shape[1] == 6:
            for row in pred:
                score = float(row[4])
                if score < conf_thresh:
                    continue
                x1 = float(np.clip((row[0] - pad_x) / max(scale, 1e-6), 0.0, float(orig_w)))
                y1 = float(np.clip((row[1] - pad_y) / max(scale, 1e-6), 0.0, float(orig_h)))
                x2 = float(np.clip((row[2] - pad_x) / max(scale, 1e-6), 0.0, float(orig_w)))
                y2 = float(np.clip((row[3] - pad_y) / max(scale, 1e-6), 0.0, float(orig_h)))
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    scores.append(score)
                    cids.append(int(row[5]))
        elif pred.ndim == 2 and pred.shape[0] > 4:
            rows = pred.T  # [N, 4 + C]
            cx, cy, bw, bh = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
            cls_scores = rows[:, 4:]
            max_scores = cls_scores.max(axis=1)
            best_cls = cls_scores.argmax(axis=1)
            keep = max_scores >= conf_thresh
            for x_c, y_c, w_b, h_b, sc, cid in zip(
                cx[keep], cy[keep], bw[keep], bh[keep], max_scores[keep], best_cls[keep]
            ):
                x1 = float(np.clip(((x_c - w_b * 0.5) - pad_x) / max(scale, 1e-6), 0.0, float(orig_w)))
                y1 = float(np.clip(((y_c - h_b * 0.5) - pad_y) / max(scale, 1e-6), 0.0, float(orig_h)))
                x2 = float(np.clip(((x_c + w_b * 0.5) - pad_x) / max(scale, 1e-6), 0.0, float(orig_w)))
                y2 = float(np.clip(((y_c + h_b * 0.5) - pad_y) / max(scale, 1e-6), 0.0, float(orig_h)))
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    scores.append(float(sc))
                    cids.append(int(cid))

        if not boxes:
            return sv.Detections.empty()

        xyxy = np.asarray(boxes, dtype=np.float32)
        conf_arr = np.asarray(scores, dtype=np.float32)
        cls_arr = np.asarray(cids, dtype=int)
        names_arr = np.asarray(
            [
                self.class_names[c] if 0 <= c < len(self.class_names) else str(c)
                for c in cls_arr
            ],
            dtype=object,
        )

        detections = sv.Detections(
            xyxy=xyxy,
            confidence=conf_arr,
            class_id=cls_arr,
            data={"class_name": names_arr},
        )
        return detections[detections.confidence >= conf_thresh]

    def predict_bgr(self, img_bgr: np.ndarray, conf_thresh: float = 0.40) -> sv.Detections:
        if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
            return sv.Detections.empty()
        if self._ctx is None:
            self._load_runtime()

        orig_h, orig_w = img_bgr.shape[:2]
        tensor, scale, pad_x, pad_y = self._preprocess(img_bgr)
        raw_out = self._forward_vulkan(tensor)
        return self._decode(raw_out, conf_thresh, scale, pad_x, pad_y, orig_w, orig_h)

    def close(self) -> None:
        self._ctx = None
