#!/usr/bin/env python3
"""DirectML ONNX Runtime backend for YOLO26 (Windows DirectX 12 GPUs/iGPUs). Draft, not currently workable."""

from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort
import supervision as sv


COCO_80_CLASSES = [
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


class DmlYoloBackend:
    def __init__(self, model_path: str, input_size: int = 640, device_id: int = 0):
        avail = ort.get_available_providers()
        providers = []
        if "DmlExecutionProvider" in avail:
            providers.append(("DmlExecutionProvider", {"device_id": int(device_id)}))
        providers.append("CPUExecutionProvider")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name

        shape = self.input_meta.shape
        h = shape[2] if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else int(input_size)
        w = shape[3] if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else int(input_size)
        self.input_h = h
        self.input_w = w
        self.input_size = f"{w}x{h}"
        self.precision = "FP16" if "float16" in str(self.input_meta.type).lower() else "FP32"

        custom_meta = self.session.get_modelmeta().custom_metadata_map or {}
        if "names" in custom_meta:
            try:
                import ast
                parsed = ast.literal_eval(custom_meta["names"])
                if isinstance(parsed, dict):
                    self.names = {int(k): str(v) for k, v in parsed.items()}
                elif isinstance(parsed, list):
                    self.names = {i: str(v) for i, v in enumerate(parsed)}
                else:
                    self.names = {i: n for i, n in enumerate(COCO_80_CLASSES)}
            except Exception:
                self.names = {i: n for i, n in enumerate(COCO_80_CLASSES)}
        else:
            self.names = {i: n for i, n in enumerate(COCO_80_CLASSES)}

    def _preprocess(self, bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        orig_h, orig_w = bgr.shape[:2]
        scale = min(self.input_w / orig_w, self.input_h / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_x = (self.input_w - new_w) // 2
        pad_y = (self.input_h - new_h) // 2
        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.precision == "FP16":
            rgb = rgb.astype(np.float16)
        chw = np.transpose(rgb, (2, 0, 1))[None, ...]
        return chw, scale, pad_x, pad_y

    def predict_bgr(self, image_bgr: np.ndarray, conf_thresh: float = 0.40) -> sv.Detections:
        orig_h, orig_w = image_bgr.shape[:2]
        tensor, scale, pad_x, pad_y = self._preprocess(image_bgr)
        outputs = self.session.run(None, {self.input_name: tensor})
        pred = np.asarray(outputs[0], dtype=np.float32)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.size == 0:
            return sv.Detections.empty()

        # Supports end-to-end [N, 6] (x1, y1, x2, y2, score, cls) and [4+C, N] transposed layouts
        boxes, scores, class_ids = [], [], []
        if pred.shape[-1] == 6:
            for row in pred:
                score = float(row[4])
                if score < conf_thresh:
                    continue
                x1 = np.clip((row[0] - pad_x) / scale, 0, orig_w)
                y1 = np.clip((row[1] - pad_y) / scale, 0, orig_h)
                x2 = np.clip((row[2] - pad_x) / scale, 0, orig_w)
                y2 = np.clip((row[3] - pad_y) / scale, 0, orig_h)
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    scores.append(score)
                    class_ids.append(int(row[5]))
        elif pred.shape[0] > 4:
            # [4 + num_classes, N] -> [N, 4 + num_classes]
            rows = pred.T
            cx, cy, bw, bh = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
            cls_scores = rows[:, 4:]
            max_scores = cls_scores.max(axis=1)
            best_cls = cls_scores.argmax(axis=1)
            keep = max_scores >= conf_thresh
            for x_c, y_c, w_b, h_b, sc, cid in zip(
                cx[keep], cy[keep], bw[keep], bh[keep], max_scores[keep], best_cls[keep]
            ):
                x1 = np.clip(((x_c - w_b * 0.5) - pad_x) / scale, 0, orig_w)
                y1 = np.clip(((y_c - h_b * 0.5) - pad_y) / scale, 0, orig_h)
                x2 = np.clip(((x_c + w_b * 0.5) - pad_x) / scale, 0, orig_w)
                y2 = np.clip(((y_c + h_b * 0.5) - pad_y) / scale, 0, orig_h)
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    scores.append(float(sc))
                    class_ids.append(int(cid))

        if not boxes:
            return sv.Detections.empty()

        xyxy = np.asarray(boxes, dtype=np.float32)
        conf_arr = np.asarray(scores, dtype=np.float32)
        cls_arr = np.asarray(class_ids, dtype=np.int32)
        names_arr = np.asarray([self.names.get(int(c), str(int(c))) for c in cls_arr], dtype=object)
        return sv.Detections(
            xyxy=xyxy,
            confidence=conf_arr,
            class_id=cls_arr,
            data={"class_name": names_arr},
        )

    def close(self):
        self.session = None
