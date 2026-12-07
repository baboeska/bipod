# backends/rtx_rfdetr.py
"""
NVIDIA TensorRT + RF-DETR backend adapter for Bipod Image Sorter.

Design notes:
- Imports `rfdetr.RFDETRInference` lazily inside `__init__` so machines without
  TensorRT / RF-DETR installed can still import the main program and other backends.
- Converts OpenCV BGR frames to RGB before calling RF-DETR inference[cite: 1].
- Normalizes results into `supervision.Detections` with `class_name` stored in
  `detections.data` so downstream sorting logic stays backend-agnostic.
"""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from .base import ImageDetector


class RtxRfdetrBackend(ImageDetector):
    """Runs RF-DETR inference via a prebuilt TensorRT (.trt) engine."""

    def __init__(self, model_path: str):
        # Lazy import avoids import-time failures on non-TensorRT systems.
        from rfdetr import RFDETRInference

        self.model_path = model_path
        self.predictor = RFDETRInference(model_path)

    def predict_bgr(self, img_bgr: np.ndarray, conf_thresh: float) -> sv.Detections:
        """
        Run detection on a BGR image array and return filtered `sv.Detections`.

        Args:
            img_bgr: Input image in OpenCV BGR uint8 format.
            conf_thresh: Minimum confidence threshold in [0.0, 1.0].
        """
        if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
            return sv.Detections.empty()

        # RF-DETR expects RGB images[cite: 1].
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        result = self.predictor.predict(
            rgb,
            threshold=conf_thresh,
            include_source_image=False,
        )

        if result is None or len(result) == 0:
            return sv.Detections.empty()

        xyxy = np.asarray(result.xyxy, dtype=np.float32)
        if xyxy.ndim != 2 or xyxy.shape[0] == 0 or xyxy.shape[1] != 4:
            return sv.Detections.empty()

        # Guard against missing optional arrays in custom or older engine outputs.
        confidence = (
            np.asarray(result.confidence, dtype=np.float32).reshape(-1)
            if getattr(result, "confidence", None) is not None
            else np.ones(len(xyxy), dtype=np.float32)
        )
        class_id = (
            np.asarray(result.class_id, dtype=int).reshape(-1)
            if getattr(result, "class_id", None) is not None
            else np.zeros(len(xyxy), dtype=int)
        )

        # Ensure class names are always available in `data["class_name"]`.
        raw_data = getattr(result, "data", None)
        data = dict(raw_data) if isinstance(raw_data, dict) else {}
        if "class_name" not in data or data["class_name"] is None:
            data["class_name"] = np.array([str(cid) for cid in class_id], dtype=object)
        else:
            data["class_name"] = np.asarray(data["class_name"], dtype=object).reshape(-1)

        # Align lengths defensively in case a custom model returns mismatched array shapes.
        n = min(len(xyxy), len(confidence), len(class_id), len(data["class_name"]))
        if n == 0:
            return sv.Detections.empty()

        detections = sv.Detections(
            xyxy=xyxy[:n],
            confidence=confidence[:n],
            class_id=class_id[:n],
            data={
                **{k: v for k, v in data.items() if k != "class_name"},
                "class_name": data["class_name"][:n],
            },
        )

        # Apply threshold consistently on the unified side as well.
        return detections[detections.confidence >= conf_thresh]
