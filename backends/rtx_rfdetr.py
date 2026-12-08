# backends/rtx_rfdetr.py
"""
NVIDIA TensorRT + RF-DETR backend adapter for Bipod Image Sorter.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from .base import ImageDetector

def _resolve_rfdetr_engine_path(model_path: str) -> str:
    p = Path(model_path)
    if p.is_file():
        return str(p)
    if p.is_dir():
        for pattern in ("*.engine", "*.plan", "*.trt"):
            matches = sorted(p.glob(pattern))
            if matches:
                return str(matches[0])
    return model_path

def _resolve_rfdetr_metadata(model_path: str) -> dict | Path | None:
    p = Path(model_path)
    meta_file: Path | None = None

    if p.is_dir():
        json_files = sorted(p.glob("*.json"))
        if json_files:
            for jf in json_files:
                if jf.name.endswith(".rfdetr.json"):
                    meta_file = jf
                    break
            if meta_file is None:
                for preferred in ("inference_metadata.json", "metadata.json"):
                    for jf in json_files:
                        if jf.name == preferred:
                            meta_file = jf
                            break
            if meta_file is None:
                meta_file = json_files[0]
    else:
        for candidate in (p.with_suffix(".json"), Path(f"{p}.rfdetr.json")):
            if candidate.is_file():
                meta_file = candidate
                break

    if meta_file is None:
        return None

    try:
        raw = json.loads(meta_file.read_text(encoding="utf-8"))
    except Exception:
        return meta_file

    # If the JSON is an envelope with an outdated artifact_sha256, pass the inner
    # metadata dict (or clear artifact_sha256) so stale digests don't block startup.
    if isinstance(raw, dict):
        if "artifact_sha256" in raw and isinstance(raw.get("metadata"), dict):
            return raw["metadata"]
        cleaned = dict(raw)
        cleaned.pop("artifact_sha256", None)
        return cleaned

    return meta_file


class RtxRfdetrBackend(ImageDetector):
    """Runs RF-DETR inference via a prebuilt TensorRT (.trt) engine or engine directory."""

    def __init__(self, model_path: str):
        # Lazy import avoids import-time failures on non-TensorRT systems.
        from rfdetr import RFDETRInference

        self.model_path = model_path
        engine_path = _resolve_rfdetr_engine_path(model_path)
        meta = _resolve_rfdetr_metadata(model_path)
        if meta is not None:
            try:
                self.predictor = RFDETRInference(engine_path, metadata=meta)
            except ValueError:
                self.predictor = RFDETRInference(engine_path)
        else:
            self.predictor = RFDETRInference(engine_path)
            
        meta = _resolve_rfdetr_metadata(model_path)
        if meta is not None:
            try:
                self.predictor = RFDETRInference(model_path, metadata=meta)
            except ValueError:
                self.predictor = RFDETRInference(model_path)
        else:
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

        # RF-DETR expects RGB images.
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

        raw_data = getattr(result, "data", None)
        data = dict(raw_data) if isinstance(raw_data, dict) else {}
        if "class_name" not in data or data["class_name"] is None:
            data["class_name"] = np.array([str(cid) for cid in class_id], dtype=object)
        else:
            data["class_name"] = np.asarray(data["class_name"], dtype=object).reshape(-1)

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

        return detections[detections.confidence >= conf_thresh]