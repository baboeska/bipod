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


def _is_vip_model(path: str) -> bool:
    """Allwinner VIPLite NBG model: a .nb file (or a directory containing one)."""
    p = Path(path)
    if p.is_file():
        return p.suffix.lower() == ".nb"
    if p.is_dir():
        return any(p.glob("*.nb"))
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
    if ext == ".nb" or _is_vip_model(model_path):
        return "vip"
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
        "Specify --backend {rtx,ov,rknn,vulkan,vip} explicitly."
    )


def _vip_kwargs_from_cfg(vc: dict[str, Any], input_size: int) -> dict[str, Any]:
    """Build VipliteYoloBackend kwargs from a `detection.vip` config dict."""
    kwargs: dict[str, Any] = dict(
        input_size=int(vc.get("input_size") or input_size or 640),
        input_dtype=str(vc.get("input_dtype", "uint8")),
        input_layout=str(vc.get("input_layout", "nhwc")),
        nms_iou=float(vc.get("nms_iou", 0.45)),
        lib_path=vc.get("lib_path"),
    )
    if vc.get("class_names"):
        kwargs["class_names"] = list(vc["class_names"])
    if vc.get("output_specs"):
        kwargs["output_specs"] = list(vc["output_specs"])
    else:
        kwargs.update(
            output_shape=tuple(vc.get("output_shape", (1, 84, 8400))),
            output_dtype=str(vc.get("output_dtype", "float32")),
            output_scale=float(vc.get("output_scale", 1.0)),
            output_zero_point=float(vc.get("output_zero_point", 0.0)),
            output_layout=str(vc.get("output_layout", "auto")),
        )
    return kwargs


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
    if backend_name in ("vip", "viplite", "nb"):
        from backends.viplite_yolo import VipliteYoloBackend
        input_size = int(getattr(args, "tile_size", None) or default_tile_size)
        # Prefer the config-supplied detection.vip block (set by bipod-video /
        # bipod-image as args.vip_cfg).  Fall back to individual CLI attrs for
        # standalone use.
        cfg = getattr(args, "vip_cfg", None)
        if isinstance(cfg, dict) and cfg:
            vc = dict(cfg)
        else:
            vc = {
                "input_dtype": getattr(args, "vip_input_dtype", "uint8"),
                "input_layout": getattr(args, "vip_input_layout", "nhwc"),
                "nms_iou": getattr(args, "vip_nms_iou", 0.45),
                "lib_path": getattr(args, "vip_lib_path", None),
                "output_shape": getattr(args, "vip_output_shape", (1, 84, 8400)),
                "output_dtype": getattr(args, "vip_output_dtype", "float32"),
                "output_scale": getattr(args, "vip_output_scale", 1.0),
                "output_zero_point": getattr(args, "vip_output_zero_point", 0.0),
                "output_layout": getattr(args, "vip_output_layout", "auto"),
            }
        return VipliteYoloBackend(model_path, **_vip_kwargs_from_cfg(vc, input_size))
    raise ValueError(f"Unsupported backend: {backend_name}")


def _build_live_backend(
    backend_choice: str,
    model_path: str,
    device: str | None,
    tile_size: int,
    vip_cfg: dict[str, Any] | None = None,
):
    """Resolve and instantiate one of `backends/` (`ov`, `rtx`, `rknn`, `vulkan`, or `vip`) lazily."""
    p = Path(model_path)
    choice = (backend_choice or "auto").lower()

    if choice == "auto":
        ext = p.suffix.lower()
        if ext == ".rknn":
            choice = "rknn"
        elif ext == ".nb" or _is_vip_model(model_path):
            choice = "vip"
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

    if choice in ("vip", "viplite", "nb"):
        from backends.viplite_yolo import VipliteYoloBackend
        vc = dict(vip_cfg or {})
        return VipliteYoloBackend(model_path, **_vip_kwargs_from_cfg(vc, tile_size))

    raise ValueError(f"Unsupported backend: {choice}")