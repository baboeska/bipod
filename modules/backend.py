"""Shared backend autodetection and factory helpers for Bipod Live and Bipod Image."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any


def detect_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None


def _has_module(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False


def _is_openvino_model(path: str) -> bool:
    p = Path(path)
    if p.is_dir():
        return any(p.glob("*.xml"))
    return p.suffix.lower() in {".xml", ".onnx"}


def _is_ncnn_model(path: str) -> bool:
    p = Path(path)
    if p.is_file():
        return p.suffix.lower() in {".param", ".bin"}
    if p.is_dir():
        return bool(list(p.glob("*.param"))) and bool(list(p.glob("*.bin")))
    return False


def _parse_vulkan_gpu_index(device: str | None) -> int:
    """Parse optional device string into a Vulkan GPU index (default: 0)."""
    if device is None:
        return 0
    text = str(device).strip()
    if text.isdigit():
        return int(text)
    if ":" in text:
        tail = text.rsplit(":", 1)[-1].strip()
        if tail.isdigit():
            return int(tail)
    return 0


def resolve_rtx_engine(model_path: str) -> str:
    """
    TensorRT needs a single .trt/.engine file. If given a directory containing
    exactly one such file, return it. Otherwise raise a clear error.
    """
    p = Path(model_path)
    if p.is_file():
        return str(p)
    if not p.is_dir():
        raise FileNotFoundError(f"Model path does not exist: {p}")

    engines = sorted(p.glob("*.trt")) + sorted(p.glob("*.engine"))
    if len(engines) == 1:
        return str(engines[0])
    if not engines:
        contents = [x.name for x in p.iterdir()][:20]
        raise FileNotFoundError(
            f"backend=rtx requires a .trt/.engine file, but {p} contains none. "
            f"Contents: {contents}"
        )
    names = [e.name for e in engines]
    raise ValueError(
        f"backend=rtx: multiple engines in {p}: {names}. "
        f"Set detection.model to one of them."
    )


def resolve_backend(requested: str, model_path: str) -> str:
    if requested != "auto":
        return requested
    ext = Path(model_path).suffix.lower()
    if ext == ".rknn":
        return "rknn"
    if _is_ncnn_model(model_path):
        if not _has_module("ncnn"):
            raise RuntimeError(
                f"Model '{model_path}' is an NCNN model but the 'ncnn' package "
                "is not importable. Install ncnn with Vulkan support or pick another backend."
            )
        return "vulkan"
    if _is_openvino_model(model_path):
        return "ov"
    if ext in {".trt", ".engine"}:
        return "rtx"
    if detect_nvidia() and _has_module("rfdetr"):
        return "rtx"
    if _has_module("rknnlite.api"):
        return "rknn"
    if _has_module("ultralytics") or _has_module("openvino"):
        return "ov"
    raise RuntimeError(
        f"Could not autodetect backend for model '{model_path}'. "
        "Specify --backend {rtx,ov,rknn,vulkan} explicitly."
    )


def build_backend(backend_name: str, model_path: str, args: Any, default_tile_size: int = 640):
    if backend_name == "rtx":
        from backends.rtx_rfdetr import RtxRfdetrBackend
        return RtxRfdetrBackend(model_path=model_path)
    if backend_name == "ov":
        from backends.ov_yolo import OvYoloBackend
        return OvYoloBackend(model_path=model_path, device=args.device)
    if backend_name == "rknn":
        from backends.rknn_yolo import RknnYoloBackend
        input_size = int(getattr(args, "tile_size", None) or default_tile_size)
        return RknnYoloBackend(model_path=model_path, input_size=input_size)
    if backend_name == "vulkan":
        from backends.vulkan_yolo import VulkanYoloBackend
        input_size = int(getattr(args, "tile_size", None) or default_tile_size)
        gpu_index = int(getattr(args, "gpu_index", None) or 0)
        return VulkanYoloBackend(
            model_path=model_path,
            input_size=input_size,
            gpu_index=gpu_index,
        )
    raise ValueError(f"Unsupported backend: {backend_name}")


def _build_live_backend(
    backend_choice: str,
    model_path: str,
    device: str | None,
    tile_size: int,
):
    """Resolve and instantiate one of `backends/` (`ov`, `rtx`, `rknn`, or `vulkan`) lazily."""
    p = Path(model_path)
    choice = (backend_choice or "auto").lower()

    if choice == "auto":
        ext = p.suffix.lower()
        if ext == ".rknn":
            choice = "rknn"
        elif ext in {".param", ".bin", ".ncnn"}:
            choice = "vulkan"
        elif p.is_dir() or ext in {".xml", ".onnx"}:
            choice = "ov"
        elif ext in {".trt", ".engine"}:
            choice = "rtx"
        else:
            for mod, name in (("rknnlite.api", "rknn"), ("rfdetr", "rtx"), ("ultralytics", "ov")):
                if _has_module(mod):
                    choice = name
                    break
            if choice == "auto":
                raise RuntimeError(f"Could not autodetect backend for model: {model_path}")

    if choice == "ov":
        from backends.ov_yolo import OvYoloBackend
        return OvYoloBackend(model_path=model_path, device=device or "AUTO")

    if choice == "rtx":
        from backends.rtx_rfdetr import RtxRfdetrBackend
        return RtxRfdetrBackend(model_path=model_path)

    if choice == "rknn":
        from backends.rknn_yolo import RknnYoloBackend
        return RknnYoloBackend(model_path=model_path, input_size=tile_size)

    if choice == "vulkan":
        from backends.vulkan_yolo import VulkanYoloBackend
        return VulkanYoloBackend(
            model_path=model_path,
            input_size=tile_size,
            gpu_index=_parse_vulkan_gpu_index(device),
        )

    raise ValueError(f"Unsupported backend: {choice}")
