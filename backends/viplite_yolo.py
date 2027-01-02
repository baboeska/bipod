#!/usr/bin/env python3
"""
Vivante VIPLite (NBG) inference backend for Bipod on Allwinner A733 (VIP9000). Untested.

Day-1 Verification Commands on the Board

ls -l /dev/vipcore /usr/include/vip_lite.h   
nm -D /usr/lib/libNBGlinker.so /usr/lib/libVIPhal.so 2>/dev/null | grep -E 'vip_|vnn_'   

Inspect the exact .nb input/output tensor shapes and dtypes from your ACUITY build before wiring output_specs.


YOLO26 -> Allwinner A733 (Vivante VIP9000, chip ID 0x1000003B) backend setup.

Host layout (Windows 11 + WSL2, amd64):
  - Project root: ~/vip9000-yolo26 (keep on Linux FS, not /mnt/c)
  - Python 3.12 venv: ~/vip-env (invoke via ~/vip-env/bin/python and pip)
  - CPU-only PyTorch wheels: install torch and torchvision with --index-url
    pointing to scheme=https, host=download.pytorch.org, path=/whl/cpu
    (avoids multi-GB CUDA wheels on the export host).
  - Remaining packages: ultralytics, onnx, onnxruntime, onnxsim,
    opencv-python-headless, numpy.

Pipeline split:
  1. Export static batch=1 YOLO26 ONNX (640x640, end2end=False, nms=None,
     opset=17) and slice the 6 separate P3/P4/P5 box and class Conv outputs
     so each tensor keeps its own quantization scale/zero-point.
  2. Compile network_binary.nb inside an x86_64 Linux ACUITY Docker container
     targeting VIP9000NANODI_PID0X1000003B (--pack-nbg-unify) using 100-300
     letterboxed (114-padded) calibration frames listed in calib/dataset.txt.
  3. Run on the A733 board via VIPLite 2.0 (libNBGlinker.so / libVIPhal.so over
     /dev/vipcore) serialized on a single worker, reshaping outputs as CHW
     and verifying cosine similarity against OnnxCpuBackend before decode.


"""

from __future__ import annotations

import ctypes
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv

from .base import ImageDetector
from .vulkan_yolo import COCO_80_CLASSES, _letterbox_bgr

DEFAULT_LIB_CANDIDATES: tuple[str, ...] = (
    "libNBGlinker.so",
    "libVIPhal.so",
    "/usr/lib/libNBGlinker.so",
    "/usr/lib/libVIPhal.so",
    "/usr/lib/aarch64-linux-gnu/libNBGlinker.so",
    "/usr/local/lib/libNBGlinker.so",
)


@dataclass(frozen=True)
class OutputSpec:
    shape: tuple[int, ...]
    dtype: np.dtype[Any]
    scale: float = 1.0
    zero_point: float = 0.0
    transpose_chw_from_hwc: bool = False


class _VipRuntime:
    """Isolated ctypes wrapper around VIPLite/NBG symbols; verify ABI on hardware."""

    def __init__(self, lib_path: str | None = None) -> None:
        self.lib, self.lib_path = self._load_lib(lib_path)
        self.network: ctypes.c_void_p | None = None
        self._initialized = False

    @staticmethod
    def _load_lib(lib_path: str | None) -> tuple[ctypes.CDLL, str]:
        candidates = [lib_path] if lib_path else list(DEFAULT_LIB_CANDIDATES)
        last_err: Exception | None = None
        for cand in candidates:
            if not cand:
                continue
            try:
                return ctypes.CDLL(cand), cand
            except OSError as exc:
                last_err = exc
        raise RuntimeError(
            f"Could not load VIPLite shared library (tried {candidates}): {last_err}"
        )

    def _resolve_sym(self, *names: str) -> Any:
        for name in names:
            if hasattr(self.lib, name):
                return getattr(self.lib, name)
        raise AttributeError(f"Missing VIPLite symbol in {self.lib_path}: {names}")

    def init_and_load(self, nbg_path: Path) -> None:
        vip_init = self._resolve_sym("vip_init", "vnn_Init")
        vip_init.restype = ctypes.c_int
        rc = int(vip_init())
        if rc != 0:
            raise RuntimeError(f"vip_init failed (rc={rc})")
        self._initialized = True

        create_net = self._resolve_sym("vip_create_network", "vip_create_network_from_file")
        prepare_net = self._resolve_sym("vip_prepare_network")
        create_net.restype = ctypes.c_int
        prepare_net.restype = ctypes.c_int

        net_handle = ctypes.c_void_p()
        rc = int(create_net(str(nbg_path).encode("utf-8"), ctypes.byref(net_handle)))
        if rc != 0 or not net_handle.value:
            raise RuntimeError(f"vip_create_network failed for {nbg_path} (rc={rc})")
        self.network = net_handle

        rc = int(prepare_net(self.network))
        if rc != 0:
            raise RuntimeError(f"vip_prepare_network failed (rc={rc})")

    def run_outputs(
        self,
        input_tensor: np.ndarray,
        outputs: list[OutputSpec],
    ) -> list[np.ndarray]:
        if self.network is None:
            raise RuntimeError("VIPLite network is not initialized")

        set_in = self._resolve_sym("vip_set_input")
        run_net = self._resolve_sym("vip_run_network")
        get_out = self._resolve_sym("vip_get_output", "vip_read_output")
        set_in.restype = ctypes.c_int
        run_net.restype = ctypes.c_int
        get_out.restype = ctypes.c_int

        in_contig = np.ascontiguousarray(input_tensor)
        rc = int(set_in(self.network, 0, ctypes.c_void_p(in_contig.ctypes.data), ctypes.c_size_t(in_contig.nbytes)))
        if rc != 0:
            raise RuntimeError(f"vip_set_input failed (rc={rc})")

        rc = int(run_net(self.network))
        if rc != 0:
            raise RuntimeError(f"vip_run_network failed (rc={rc})")

        results: list[np.ndarray] = []
        for idx, spec in enumerate(outputs):
            buf = np.empty(spec.shape, dtype=spec.dtype)
            rc = int(get_out(self.network, idx, ctypes.c_void_p(buf.ctypes.data), ctypes.c_size_t(buf.nbytes)))
            if rc != 0:
                raise RuntimeError(f"vip_get_output[{idx}] failed (rc={rc})")

            arr = buf.astype(np.float32, copy=False)
            if np.issubdtype(spec.dtype, np.integer) and spec.scale != 1.0:
                arr = (arr - spec.zero_point) * spec.scale
            if spec.transpose_chw_from_hwc and arr.ndim == 3:
                arr = np.transpose(arr, (2, 0, 1))
            results.append(arr)
        return results

    def close(self) -> None:
        net = self.network
        self.network = None
        if net is not None:
            for sym in ("vip_finish_network", "vip_destroy_network"):
                fn = getattr(self.lib, sym, None)
                if fn is not None:
                    try:
                        fn(net)
                    except Exception:
                        pass
        if self._initialized:
            destroy_fn = getattr(self.lib, "vip_destroy", None)
            if destroy_fn is not None:
                try:
                    destroy_fn()
                except Exception:
                    pass
            self._initialized = False


class VipliteYoloBackend(ImageDetector):
    """Bipod ImageDetector adapter for Allwinner A733 Vivante VIP9000 (.nb)."""

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        class_names: list[str] | None = None,
        nms_iou: float = 0.45,
        lib_path: str | None = None,
        input_dtype: str = "uint8",
        input_layout: str = "nhwc",
        output_specs: list[dict[str, Any]] | None = None,
        output_shape: tuple[int, ...] = (1, 84, 8400),
        output_dtype: str = "float32",
        output_scale: float = 1.0,
        output_zero_point: float = 0.0,
        transpose_chw_from_hwc_meta: bool = False,
    ) -> None:
        self.model_path = str(model_path)
        self.input_w = int(input_size)
        self.input_h = int(input_size)
        self.nms_iou = float(nms_iou)
        self.lib_path = lib_path
        self.input_dtype = np.dtype(input_dtype)
        self.input_layout = input_layout.lower()
        self.class_names = (
            list(class_names) if class_names is not None else list(COCO_80_CLASSES)
        )
        self._lock = threading.Lock()
        self._rt: _VipRuntime | None = None

        if output_specs:
            self.output_specs = [
                OutputSpec(
                    shape=tuple(int(d) for d in item["shape"]),
                    dtype=np.dtype(item.get("dtype", "float32")),
                    scale=float(item.get("scale", 1.0)),
                    zero_point=float(item.get("zero_point", 0.0)),
                    transpose_chw_from_hwc=bool(item.get("transpose_chw_from_hwc", False)),
                )
                for item in output_specs
            ]
        else:
            self.output_specs = [
                OutputSpec(
                    shape=tuple(int(d) for d in output_shape),
                    dtype=np.dtype(output_dtype),
                    scale=float(output_scale),
                    zero_point=float(output_zero_point),
                    transpose_chw_from_hwc=bool(transpose_chw_from_hwc_meta),
                )
            ]

        self._load_runtime()

    @property
    def input_size(self) -> int:
        return self.input_w

    @input_size.setter
    def input_size(self, value: int) -> None:
        sz = max(32, int(value))
        self.input_w = sz
        self.input_h = sz

    def _load_runtime(self) -> None:
        nb_file = Path(self.model_path)
        if not nb_file.exists():
            raise FileNotFoundError(f"VIPLite .nb model not found: {self.model_path}")
        rt = _VipRuntime(self.lib_path)
        rt.init_and_load(nb_file)
        self._rt = rt

    def _preprocess(self, img_bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        canvas, scale, pad_x, pad_y = _letterbox_bgr(img_bgr, self.input_w, self.input_h)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        if self.input_dtype == np.uint8:
            tensor = rgb if self.input_layout == "nhwc" else np.transpose(rgb, (2, 0, 1))
            tensor = tensor[None, ...].astype(np.uint8, copy=False)
        else:
            norm = rgb.astype(np.float32) / 255.0
            tensor = norm if self.input_layout == "nhwc" else np.transpose(norm, (2, 0, 1))
            tensor = tensor[None, ...].astype(self.input_dtype, copy=False)
        return np.ascontiguousarray(tensor), scale, pad_x, pad_y

    def _decode(
        self,
        outputs: list[np.ndarray],
        conf_thresh: float,
        scale: float,
        pad_x: float,
        pad_y: float,
        orig_w: int,
        orig_h: int,
    ) -> sv.Detections:
        if not outputs:
            return sv.Detections.empty()

        pred = outputs[0]
        if pred.ndim == 3:
            pred = pred[0]
        if pred.size == 0 or pred.ndim != 2:
            return sv.Detections.empty()

        inv_scale = 1.0 / max(float(scale), 1e-6)
        max_w, max_h = float(orig_w), float(orig_h)
        boxes: list[list[float]] = []
        scores: list[float] = []
        cids: list[int] = []

        if pred.shape[1] == 6:
            rows = pred[pred[:, 4] >= conf_thresh]
            for x1, y1, x2, y2, sc, cid in rows:
                bx1 = float(np.clip((x1 - pad_x) * inv_scale, 0.0, max_w))
                by1 = float(np.clip((y1 - pad_y) * inv_scale, 0.0, max_h))
                bx2 = float(np.clip((x2 - pad_x) * inv_scale, 0.0, max_w))
                by2 = float(np.clip((y2 - pad_y) * inv_scale, 0.0, max_h))
                if bx2 > bx1 and by2 > by1:
                    boxes.append([bx1, by1, bx2, by2])
                    scores.append(float(sc))
                    cids.append(int(round(float(cid))))
        else:
            rows = pred.T if pred.shape[0] < pred.shape[1] else pred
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
                bx1 = float(np.clip(((x_c - w_b * 0.5) - pad_x) * inv_scale, 0.0, max_w))
                by1 = float(np.clip(((y_c - h_b * 0.5) - pad_y) * inv_scale, 0.0, max_h))
                bx2 = float(np.clip(((x_c + w_b * 0.5) - pad_x) * inv_scale, 0.0, max_w))
                by2 = float(np.clip(((y_c + h_b * 0.5) - pad_y) * inv_scale, 0.0, max_h))
                if bx2 > bx1 and by2 > by1:
                    boxes.append([bx1, by1, bx2, by2])
                    scores.append(float(sc))
                    cids.append(int(cid))

        if not boxes:
            return sv.Detections.empty()

        cls_arr = np.asarray(cids, dtype=int)
        names_arr = np.asarray(
            [self.class_names[c] if 0 <= c < len(self.class_names) else str(c) for c in cls_arr],
            dtype=object,
        )
        detections = sv.Detections(
            xyxy=np.asarray(boxes, dtype=np.float32),
            confidence=np.asarray(scores, dtype=np.float32),
            class_id=cls_arr,
            data={"class_name": names_arr},
        )
        if len(detections) > 1 and 0.0 < self.nms_iou < 1.0:
            detections = detections.with_nms(threshold=self.nms_iou, class_agnostic=False)
        return detections

    def predict_bgr(self, img_bgr: np.ndarray, conf_thresh: float = 0.40) -> sv.Detections:
        if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
            return sv.Detections.empty()

        orig_h, orig_w = img_bgr.shape[:2]
        tensor, scale, pad_x, pad_y = self._preprocess(img_bgr)

        with self._lock:
            if self._rt is None:
                self._load_runtime()
            assert self._rt is not None
            outputs = self._rt.run_outputs(tensor, self.output_specs)

        return self._decode(outputs, conf_thresh, scale, pad_x, pad_y, orig_w, orig_h)

    def close(self) -> None:
        with self._lock:
            rt = self._rt
            self._rt = None
        if rt is not None:
            rt.close()
