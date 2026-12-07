# backends/ov_yolo.py
"""
OpenVINO + YOLO backend adapter for Bipod Image Sorter.

Design notes:
- Imports `ultralytics.YOLO` lazily inside `__init__` so environments without
  Ultralytics / OpenVINO do not fail at import time.
- Normalizes device names (`AUTO`, `CPU`, `GPU`, `NPU`) case-insensitively while
  preserving multi-device selectors such as `GPU.0` or `GPU.1`.
- Guards against `None` or zero-length `results.boxes` before tensor conversion,
  preventing crashes during tiled inference on images with no detections.
- Populates `detections.data["class_name"]` using `model.names` so downstream
  sorting logic stays backend-agnostic.
"""

from __future__ import annotations

import numpy as np
import supervision as sv

from .base import ImageDetector

DEFAULT_OV_DEVICE = "AUTO"


def normalize_ov_device(device_str: str | None) -> str:
    """Normalize standard OpenVINO device names while keeping specific IDs like GPU.1."""
    cleaned = (device_str or "").strip()
    if not cleaned:
        return DEFAULT_OV_DEVICE
    lower = cleaned.lower()
    if lower in {"auto", "cpu", "gpu", "npu"}:
        return lower.upper()
    return cleaned


class OvYoloBackend(ImageDetector):
    """Runs YOLO detection via OpenVINO / Ultralytics on CPU, GPU, or NPU."""

    def __init__(self, model_path: str, device: str = DEFAULT_OV_DEVICE):
        # Lazy import keeps startup clean on machines that only use RTX or RKNN.
        from ultralytics import YOLO

        self.model_path = model_path
        self.device = normalize_ov_device(device)
        self.model = YOLO(model_path, task="detect")
        self.names = getattr(self.model, "names", {}) or {}

    def _resolve_class_name(self, class_id: int) -> str:
        """Map a numeric class ID to its human-readable label when available."""
        if isinstance(self.names, dict):
            return str(self.names.get(class_id, class_id))
        if isinstance(self.names, (list, tuple)) and 0 <= class_id < len(self.names):
            return str(self.names[class_id])
        return str(class_id)

    def predict_bgr(self, img_bgr: np.ndarray, conf_thresh: float) -> sv.Detections:
        """
        Run detection on a BGR image array and return filtered `sv.Detections`.

        Args:
            img_bgr: Input image in OpenCV BGR uint8 format.
            conf_thresh: Minimum confidence threshold in [0.0, 1.0].
        """
        if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
            return sv.Detections.empty()

        results = self.model.predict(
            img_bgr,
            conf=conf_thresh,
            verbose=False,
            device=self.device,
        )
        if not results:
            return sv.Detections.empty()

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return sv.Detections.empty()

        xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
        if xyxy.ndim != 2 or xyxy.shape[0] == 0 or xyxy.shape[1] != 4:
            return sv.Detections.empty()

        confidence = (
            boxes.conf.cpu().numpy().astype(np.float32).reshape(-1)
            if getattr(boxes, "conf", None) is not None
            else np.ones(len(xyxy), dtype=np.float32)
        )
        class_id = (
            boxes.cls.cpu().numpy().astype(int).reshape(-1)
            if getattr(boxes, "cls", None) is not None
            else np.zeros(len(xyxy), dtype=int)
        )
        class_names = np.array(
            [self._resolve_class_name(int(cid)) for cid in class_id],
            dtype=object,
        )

        # Align array lengths defensively against any malformed model output.
        n = min(len(xyxy), len(confidence), len(class_id), len(class_names))
        if n == 0:
            return sv.Detections.empty()

        detections = sv.Detections(
            xyxy=xyxy[:n],
            confidence=confidence[:n],
            class_id=class_id[:n],
            data={"class_name": class_names[:n]},
        )

        # Filter explicitly by threshold so behavior stays consistent across all backends.
        return detections[detections.confidence >= conf_thresh]
