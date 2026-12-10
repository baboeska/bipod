"""
Rockchip RKNN NPU + YOLO backend adapter for Bipod Image Sorter.

Design notes:
- Imports `rknnlite.api.RKNNLite` lazily inside `__init__` so non-RKNN hosts
  (x86/NVIDIA/OpenVINO) never fail at import time.
- Letterboxes BGR -> RGB frames to `(input_size, input_size)` and maps boxes
  back to the original unpadded image coordinates so downstream consumers
  receive consistent pixel boxes.
- Supports split `(1, 4, N)` + `(1, nc, N)` heads, YOLOv5, YOLO11 / end-to-end /
  raw outputs, and YOLO26 split-head output layouts.
- Implements `close()` to release the RKNN NPU runtime cleanly.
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

    @property
    def input_size(self) -> int:
        return self.input_w

    @input_size.setter
    def input_size(self, value: int) -> None:
        sz = max(32, int(value))
        self.input_w = sz
        self.input_h = sz

    @staticmethod
    def _resolve_ncnn_pair(model_path: str) -> tuple[Path, Path]:
        p = Path(model_path)
        if not p.exists():
            raise FileNotFoundError(f"Vulkan model artifact not found: {model_path}")

        if p.is_dir():
            params = sorted(p.glob("*.param"))
            bins = sorted(p.glob("*.bin"))
            if not params or not bins:
                raise FileNotFoundError(
                    f"Expected .param and .bin files inside NCNN directory: {p}"
                )
            param_file = next((f for f in params if "ncnn" in f.name.lower()), params[0])
            bin_file = param_file.with_suffix(".bin")
            if not bin_file.exists():
                bin_file = bins[0]
            return param_file, bin_file

        if p.suffix.lower() == ".param":
            bin_file = p.with_suffix(".bin")
            if not bin_file.exists():
                raise FileNotFoundError(f"Matching .bin file not found for param: {p}")
            return p, bin_file

        if p.suffix.lower() == ".bin":
            param_file = p.with_suffix(".param")
            if not param_file.exists():
                raise FileNotFoundError(f"Matching .param file not found for bin: {p}")
            return param_file, p

        if p.suffix.lower() == ".ncnn":
            param_file = p.with_name(f"{p.stem}.ncnn.param")
            bin_file = p.with_name(f"{p.stem}.ncnn.bin")
            if param_file.exists() and bin_file.exists():
                return param_file, bin_file
            alt_param = p.with_suffix(".param")
            alt_bin = p.with_suffix(".bin")
            if alt_param.exists() and alt_bin.exists():
                return alt_param, alt_bin
            raise FileNotFoundError(f"Could not resolve .param/.bin pair for: {p}")

        raise ValueError(f"Unsupported NCNN model path: {model_path}")


    @staticmethod
    def _parse_io_blob_names(param_path: Path) -> tuple[str, str]:
        """Detect input and output blob names from an NCNN .param file."""
        in_name = "in0"
        out_name = "out0"
        try:
            lines = [
                ln.strip()
                for ln in param_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            # NCNN .param header has magic (7767517), layer_count, blob_count on line 2
            layer_lines = lines[2:] if len(lines) > 2 else lines
            for ln in layer_lines:
                parts = ln.split()
                if len(parts) >= 2 and parts[0] == "Input":
                    in_name = parts[1]
                    break
            for ln in reversed(layer_lines):
                parts = ln.split()
                if len(parts) >= 5 and parts[0] != "Input":
                    try:
                        n_in = int(parts[2])
                        n_out = int(parts[3])
                    except ValueError:
                        continue
                    out_start = 4 + n_in
                    if n_out >= 1 and len(parts) > out_start:
                        out_name = parts[out_start]
                        break
        except Exception:
            pass
        return in_name, out_name

    def _load_runtime(self) -> None:
        """Initialize ncnn.Net with Vulkan compute enabled when a GPU is available."""
        try:
            import ncnn
        except ImportError as exc:
            raise RuntimeError(
                "Python 'ncnn' package is not installed in the active environment."
            ) from exc

        param_file, bin_file = self._resolve_ncnn_pair(self.model_path)
        in_blob, out_blob = self._parse_io_blob_names(param_file)

        gpu_count = 0
        try:
            gpu_count = int(ncnn.get_gpu_count())
        except Exception:
            gpu_count = 0

        use_vulkan = gpu_count > 0
        net = ncnn.Net()
        net.opt.use_vulkan_compute = use_vulkan
        net.opt.use_fp16_packed = bool(self.use_fp16)
        net.opt.use_fp16_storage = bool(self.use_fp16)
        net.opt.use_fp16_arithmetic = bool(self.use_fp16)

        selected_gpu = self.gpu_index
        if use_vulkan:
            if selected_gpu < 0 or selected_gpu >= gpu_count:
                selected_gpu = 0
            if hasattr(net, "set_vulkan_device"):
                net.set_vulkan_device(selected_gpu)

        if net.load_param(str(param_file)) != 0:
            raise RuntimeError(f"ncnn failed to load param file: {param_file}")
        if net.load_model(str(bin_file)) != 0:
            raise RuntimeError(f"ncnn failed to load model weights: {bin_file}")

        self._ctx = {
            "ncnn": ncnn,
            "net": net,
            "param_file": str(param_file),
            "bin_file": str(bin_file),
            "in_blob": in_blob,
            "out_blob": out_blob,
            "vulkan_enabled": use_vulkan,
            "gpu_index": selected_gpu if use_vulkan else None,
        }

    def _preprocess(self, img_bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        canvas, scale, pad_x, pad_y = _letterbox_bgr(img_bgr, self.input_w, self.input_h)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.use_fp16:
            rgb = rgb.astype(np.float16)
        nchw = np.transpose(rgb, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(nchw), scale, pad_x, pad_y

    def _forward_vulkan(self, tensor_nchw: np.ndarray) -> np.ndarray:
        """
        Run ncnn inference from the preprocessed NCHW tensor.
        `tensor_nchw` comes from `_preprocess()` as float16/float32 in [0.0, 1.0]
        with shape [1, 3, H, W].
        """
        if not isinstance(self._ctx, dict) or "net" not in self._ctx:
            self._load_runtime()

        ncnn = self._ctx["ncnn"]
        net = self._ctx["net"]
        in_blob = self._ctx["in_blob"]
        out_blob = self._ctx["out_blob"]

        arr = np.asarray(tensor_nchw, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[0]  # [3, H, W]
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D CHW or 4D NCHW tensor, got shape {tensor_nchw.shape}")

        c, h, w = arr.shape
        mat_in = ncnn.Mat(w, h, c)
        np.copyto(np.asarray(mat_in, dtype=np.float32), arr)

        ex = net.create_extractor()
        if hasattr(ex, "set_vulkan_compute"):
            ex.set_vulkan_compute(bool(self._ctx.get("vulkan_enabled", False)))

        if ex.input(in_blob, mat_in) != 0:
            raise RuntimeError(f"ncnn extractor failed feeding input blob '{in_blob}'")

        ret, mat_out = ex.extract(out_blob)
        if ret != 0 or mat_out is None:
            raise RuntimeError(f"ncnn extractor failed reading output blob '{out_blob}'")

        out_np = np.array(mat_out, dtype=np.float32, copy=True)
        # ncnn.Mat often exposes 2D [w, h] for a single-channel 2D matrix [C_out, N]
        if out_np.ndim == 2 and mat_out.c == 1 and mat_out.h > 1 and mat_out.w > 1:
            # Keep [1, H, W] -> [1, 4+C, N] if needed by _decode()
            out_np = out_np[None, ...]
        return out_np

    def _decode(
        self,
        raw_out: Any,
        conf_thresh: float,
        scale: float,
        pad_x: float,
        pad_y: float,
        orig_w: int,
        orig_h: int,
        nms_iou: float = 0.45,
    ) -> sv.Detections:
        pred = np.asarray(raw_out, dtype=np.float32)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.size == 0 or pred.ndim != 2:
            return sv.Detections.empty()

        boxes: list[list[float]] = []
        scores: list[float] = []
        cids: list[int] = []

        inv_scale = 1.0 / max(float(scale), 1e-6)
        max_w = float(orig_w)
        max_h = float(orig_h)

        if pred.shape[1] == 6:
            # End-to-end / post-NMS rows: [N, 6] -> (x1, y1, x2, y2, score, cls)
            keep_mask = pred[:, 4] >= conf_thresh
            for row in pred[keep_mask]:
                x1 = float(np.clip((row[0] - pad_x) * inv_scale, 0.0, max_w))
                y1 = float(np.clip((row[1] - pad_y) * inv_scale, 0.0, max_h))
                x2 = float(np.clip((row[2] - pad_x) * inv_scale, 0.0, max_w))
                y2 = float(np.clip((row[3] - pad_y) * inv_scale, 0.0, max_h))
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    scores.append(float(row[4]))
                    cids.append(int(round(float(row[5]))))
        elif pred.shape[0] > 4 or pred.shape[1] > 4:
            # Standard YOLO head: transpose to [N, 4 + C] if channels are on axis 0
            rows = pred.T if pred.shape[0] <= pred.shape[1] and pred.shape[0] > 4 else pred
            if rows.shape[1] <= 4:
                return sv.Detections.empty()

            cx, cy, bw, bh = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
            cls_scores = rows[:, 4:]
            max_scores = cls_scores.max(axis=1)
            best_cls = cls_scores.argmax(axis=1)
            keep = max_scores >= conf_thresh

            for x_c, y_c, w_b, h_b, sc, cid in zip(
                cx[keep], cy[keep], bw[keep], bh[keep], max_scores[keep], best_cls[keep]
            ):
                x1 = float(np.clip(((x_c - w_b * 0.5) - pad_x) * inv_scale, 0.0, max_w))
                y1 = float(np.clip(((y_c - h_b * 0.5) - pad_y) * inv_scale, 0.0, max_h))
                x2 = float(np.clip(((x_c + w_b * 0.5) - pad_x) * inv_scale, 0.0, max_w))
                y2 = float(np.clip(((y_c + h_b * 0.5) - pad_y) * inv_scale, 0.0, max_h))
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
        detections = detections[detections.confidence >= conf_thresh]
        if len(detections) > 1 and 0.0 < nms_iou < 1.0:
            detections = detections.with_nms(threshold=float(nms_iou), class_agnostic=False)
        return detections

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
        ctx = self._ctx
        self._ctx = None
        if isinstance(ctx, dict):
            net = ctx.get("net")
            if net is not None and hasattr(net, "clear"):
                try:
                    net.clear()
                except Exception:
                    pass
