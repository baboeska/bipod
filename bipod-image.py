#!/usr/bin/env python3
"""
Unified Bipod Image Batch Sorter (`bipod-image.py`) - Standalone (no bipod_forensic dependency)

Batch-sorts images into folders based on object detections across:
  - rtx  : NVIDIA TensorRT + RF-DETR
  - ov   : OpenVINO + YOLO (CPU / GPU / NPU / AUTO)
  - rknn : Rockchip RKNN NPU + YOLO models
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import sys
import time
from zoneinfo import ZoneInfo
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
import supervision as sv
from tqdm import tqdm

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]


# --- DEFAULT CONFIGURATION ---
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = "config.yaml"
DEFAULT_BACKEND = "auto"
DEFAULT_SOURCE = "~/Pictures"
DEFAULT_OUTPUT = "~/Pictures_Sorted"
DEFAULT_CONF = 0.40
DEFAULT_MODE = "auto"
DEFAULT_MULTI_MODE = "combine"
DEFAULT_TILE_THRESHOLD = 1000
DEFAULT_TILE_SIZE = 640
DEFAULT_TILE_OVERLAP = 100
DEFAULT_MAX_EDGE = 3840
DEFAULT_DEVICE = "AUTO"

_PERF_PATCHED = True

DEFAULT_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_PIXELS = 100_000_000

PRIORITY: list[str] = [
    "person", "car", "bus", "truck", "motorcycle", "bicycle", "train", "boat",
    "cow", "sheep", "horse", "bird", "dog", "cat",
]
PRIORITY_RANK: dict[str, int] = {name.lower(): idx for idx, name in enumerate(PRIORITY)}

_SAFE_CATEGORY_RE = re.compile(r"[^a-z0-9+ _\-]", re.IGNORECASE)

IMAGE_EXTENSIONS: set[str] = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp",
}
JPEG_EXTENSIONS: set[str] = {".jpg", ".jpeg"}

Image.MAX_IMAGE_PIXELS = DEFAULT_MAX_PIXELS * 2


class StandaloneForensicConfig:
    """Self-contained forensic settings replacing bipod_forensic.ForensicConfig."""

    def __init__(
        self,
        watermark_enabled: bool = False,
        watermark_position: str = "bottom_left",
        watermark_compact: str | bool = "auto",
        watermark_transparency: float = 0.85,
        jpeg_quality: int = 92,
        jpeg_metadata_enabled: bool = True,
        processor_metadata_enabled: bool = True,
        snapshot_hash_enabled: bool = True,
        source_video_hash_enabled: bool = False,
        write_sidecar: bool = True,
    ) -> None:
        self.watermark_enabled = bool(watermark_enabled)
        self.watermark_position = str(watermark_position or "bottom_left")
        self.watermark_compact = watermark_compact
        self.watermark_transparency = max(0.0, min(1.0, float(watermark_transparency)))
        self.jpeg_quality = max(1, min(100, int(jpeg_quality)))
        self.jpeg_metadata_enabled = bool(jpeg_metadata_enabled)
        self.processor_metadata_enabled = bool(processor_metadata_enabled)
        self.snapshot_hash_enabled = bool(snapshot_hash_enabled)
        self.source_video_hash_enabled = bool(source_video_hash_enabled)
        self.write_sidecar = bool(write_sidecar)


# ---------------------------------------------------------------------------
# Timezone & config helpers
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _resolve_tzinfo(tz_spec: str | None):
    if not tz_spec or not str(tz_spec).strip():
        return datetime.now().astimezone().tzinfo
    spec = str(tz_spec).strip()
    try:
        return ZoneInfo(spec)
    except Exception:
        pass
    m = re.match(r"^[A-Za-z_]+([+-]?\d+(?::\d+)?)", spec)
    if m:
        try:
            hours = float(m.group(1).split(":")[0])
            return timezone(timedelta(hours=-hours))
        except Exception:
            pass
    return datetime.now().astimezone().tzinfo


def _now_stamped(tz_spec: str | None) -> datetime:
    return datetime.now(_resolve_tzinfo(tz_spec))


def _find_default_config() -> Path | None:
    candidates = [
        Path.cwd() / DEFAULT_CONFIG,
        SCRIPT_DIR / DEFAULT_CONFIG,
        Path.cwd() / "bipod-live-config.yaml",
        SCRIPT_DIR / "bipod-live-config.yaml",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def _normalize_class_set(raw) -> set[str]:
    if not isinstance(raw, list):
        return set()
    return {str(x).strip().lower() for x in raw if str(x).strip()}


def _section(data: dict, name: str) -> dict:
    v = data.get(name)
    return v if isinstance(v, dict) else {}


def _extract_priority_list(data: dict) -> list[str] | None:
    sections = [
        data,
        _section(data, "detection"),
        _section(data, "sorting"),
        _section(data, "recording"),
    ]
    for sec in sections:
        for key in ("priority", "class_priority", "priorities"):
            val = sec.get(key)
            if isinstance(val, list) and val:
                cleaned = [str(x).strip() for x in val if str(x).strip()]
                if cleaned:
                    return cleaned
    return None


def _extract_multi_mode(data: dict) -> str | None:
    sections = [_section(data, "sorting"), _section(data, "detection"), data]
    for sec in sections:
        for key in ("multi_category_mode", "multi_category"):
            val = sec.get(key)
            if isinstance(val, str) and val.strip():
                norm = val.strip().lower()
                if norm in {"combine", "copy_each", "single"}:
                    return norm
    return None


def _extract_int_setting(data: dict, keys: tuple[str, ...]) -> int | None:
    sections = [_section(data, "detection"), _section(data, "sorting"), data]
    for sec in sections:
        for key in keys:
            val = sec.get(key)
            if val is not None and str(val).strip() != "":
                try:
                    return int(val)
                except (TypeError, ValueError):
                    pass
    return None


def load_config_settings(config_arg: str | None) -> dict:
    """Load model, backend, confidence, tile_size, class filters, timezone, priority, and forensics."""
    result = {
        "model_path": None,
        "backend": None,
        "device": None,
        "gpu_index": None,
        "config_path": None,
        "priority": None,
        "multi_mode": None,
        "confidence": None,
        "tile_size": None,
        "tile_overlap": None,
        "tile_threshold": None,
        "classes": set(),
        "exclude": set(),
        "timezone": None,
        "forensics": {},
    }
    explicit = config_arg is not None and str(config_arg).strip() != ""
    if explicit:
        cfg_path = Path(os.path.expandvars(str(config_arg))).expanduser()
        cfg_path = (cfg_path if cfg_path.is_absolute() else (Path.cwd() / cfg_path)).resolve()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
    else:
        cfg_path = _find_default_config()
        if cfg_path is None:
            return result

    if yaml is None:
        raise RuntimeError("PyYAML is required to read YAML config files (pip install PyYAML)")

    with cfg_path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML root in {cfg_path}: expected mapping")

    result["config_path"] = cfg_path
    result["priority"] = _extract_priority_list(data)
    result["multi_mode"] = _extract_multi_mode(data)
    result["tile_size"] = _extract_int_setting(data, ("tile_size", "tile_wh"))
    result["tile_overlap"] = _extract_int_setting(data, ("tile_overlap",))
    result["tile_threshold"] = _extract_int_setting(data, ("tile_threshold",))
    result["timezone"] = data.get("timezone")

    if isinstance(data.get("forensics"), dict):
        result["forensics"] = dict(data["forensics"])

    classes = _normalize_class_set(data.get("classes"))
    exclude = _normalize_class_set(data.get("exclude"))

    det = _section(data, "detection")
    if det:
        if not classes:
            classes = _normalize_class_set(det.get("classes"))
        if not exclude:
            exclude = _normalize_class_set(det.get("exclude"))

        raw_conf = det.get("confidence", det.get("confidence_floor"))
        if raw_conf is not None:
            try:
                result["confidence"] = float(raw_conf)
            except (TypeError, ValueError):
                pass

        raw_model = det.get("model")
        if raw_model is not None and str(raw_model).strip() != "":
            if isinstance(raw_model, dict):
                model_str = None
                for key in ("path", "file", "weights", "name"):
                    val = raw_model.get(key)
                    if isinstance(val, str) and val.strip():
                        model_str = val.strip()
                        break
                if raw_model.get("backend") and not result["backend"]:
                    result["backend"] = str(raw_model["backend"]).strip().lower()
                if raw_model.get("device") and not result["device"]:
                    result["device"] = str(raw_model["device"]).strip()
            else:
                model_str = str(raw_model).strip()

            if model_str:
                model_p = Path(os.path.expandvars(model_str)).expanduser()
                model_p = (model_p if model_p.is_absolute() else (cfg_path.parent / model_p)).resolve()
                result["model_path"] = str(model_p)

        if not result["backend"]:
            raw_backend = det.get("backend")
            if isinstance(raw_backend, str) and raw_backend.strip():
                result["backend"] = raw_backend.strip().lower()
        if not result["device"]:
            raw_device = det.get("device")
            if isinstance(raw_device, str) and raw_device.strip():
                result["device"] = raw_device.strip()
        if result["gpu_index"] is None:
            raw_gpu = det.get("gpu_index")
            if raw_gpu is not None and str(raw_gpu).strip() != "":
                try:
                    result["gpu_index"] = int(raw_gpu)
                except (TypeError, ValueError):
                    pass

    result["classes"] = classes
    result["exclude"] = exclude
    return result


def build_forensic_config(forensics_cfg: dict) -> StandaloneForensicConfig:
    """Build a standalone forensic configuration from `forensics:`."""
    return StandaloneForensicConfig(
        watermark_enabled=bool(forensics_cfg.get("watermark_enabled", False)),
        watermark_position=forensics_cfg.get("watermark_position", "bottom_left"),
        watermark_compact=forensics_cfg.get("watermark_compact", "auto"),
        watermark_transparency=float(forensics_cfg.get("watermark_transparency", 0.85)),
        jpeg_quality=int(forensics_cfg.get("jpeg_quality", 92)),
        jpeg_metadata_enabled=bool(forensics_cfg.get("jpeg_metadata_enabled", True)),
        processor_metadata_enabled=True,
        snapshot_hash_enabled=bool(forensics_cfg.get("sha256_enabled", True)),
        source_video_hash_enabled=False,
        write_sidecar=bool(forensics_cfg.get("write_sidecar", True)),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bipod-image",
        description="Unified batch image sorter for RTX (RF-DETR), OpenVINO (YOLO), Vulkan (NCNN) and RKNN (YOLO).",
    )
    parser.add_argument("--config", default=None,
                        help=f"path to YAML config (default: auto-detect {DEFAULT_CONFIG})")
    parser.add_argument("--backend", "-b",
                        choices=["auto", "rtx", "ov", "rknn", "vulkan"], default=DEFAULT_BACKEND,
                        help="inference backend: auto (default), rtx, ov, rknn, or vulkan")
    parser.add_argument("--input", "-i", default=DEFAULT_SOURCE,
                        help=f"source directory to scan (default: {DEFAULT_SOURCE})")
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT,
                        help=f"destination root for sorted folders (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--model", "-m", default=None,
                        help="path to model file or OpenVINO model directory (overrides detection.model in config)")
    parser.add_argument("--multi-mode",
                        choices=["combine", "copy_each", "single"], default=DEFAULT_MULTI_MODE,
                        help=f"multi-class folder mode (default: {DEFAULT_MULTI_MODE})")
    parser.add_argument("--conf", "-c", type=float, default=None,
                        help=f"detection confidence threshold (default: config or {DEFAULT_CONF})")
    parser.add_argument("--mode", choices=["resize", "tile", "auto", "both", "hybrid"],
                        default=DEFAULT_MODE,
                        help=f"detection tiling/resize mode (default: {DEFAULT_MODE})")
    parser.add_argument("--tile-size", type=int, default=None,
                        help=f"tile width/height (default: config or {DEFAULT_TILE_SIZE})")
    parser.add_argument("--tile-overlap", type=int, default=None,
                        help=f"tile overlap (default: config or {DEFAULT_TILE_OVERLAP})")
    parser.add_argument("--tile-threshold", type=int, default=None,
                        help=f"long-edge threshold for tiling (default: config or {DEFAULT_TILE_THRESHOLD})")
    parser.add_argument("--max-edge", type=int, default=DEFAULT_MAX_EDGE,
                        help=f"max long edge before resize (default: {DEFAULT_MAX_EDGE})")
    parser.add_argument("--device", default=None,
                        help=f"device selector for OpenVINO backend (default: config or {DEFAULT_DEVICE})")
    parser.add_argument("--gpu-index", type=int, default=None,
                        help="Vulkan GPU index (default: config detection.gpu_index or 0; "
                             "RX 580 is index 1 when Intel UHD is 0)")
    parser.add_argument("--dry-run", action="store_true",
                        help="preview routing decisions without writing sorted files, ledger, or manifest")
    parser.add_argument("--watermark", dest="watermark", action="store_true",
                        help="force-enable visible forensic watermark")
    parser.add_argument("--no-watermark", dest="watermark", action="store_false",
                        help="force-disable visible forensic watermark")
    parser.set_defaults(watermark=None)
    parser.add_argument("--watermark-position",
                        choices=["bottom_left", "bottom_right", "top_left", "top_right"],
                        default=None,
                        help="preferred corner for visible watermark")
    parser.add_argument("--watermark-compact",
                        choices=["auto", "true", "false"], default=None,
                        help="compact watermark layout mode")
    parser.add_argument("--no-snapshot-hash", action="store_true",
                        help="disable SHA-256 hashing of exported files")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Backend autodetection & factory
# ---------------------------------------------------------------------------

def detect_nvidia():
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


def build_backend(backend_name: str, model_path: str, args):
    if backend_name == "rtx":
        from backends.rtx_rfdetr import RtxRfdetrBackend
        return RtxRfdetrBackend(model_path=model_path)
    if backend_name == "ov":
        from backends.ov_yolo import OvYoloBackend
        return OvYoloBackend(model_path=model_path, device=args.device)
    if backend_name == "rknn":
        from backends.rknn_yolo import RknnYoloBackend
        input_size = int(getattr(args, "tile_size", None) or DEFAULT_TILE_SIZE)
        return RknnYoloBackend(model_path=model_path, input_size=input_size)
    if backend_name == "vulkan":
        from backends.vulkan_yolo import VulkanYoloBackend
        input_size = int(getattr(args, "tile_size", None) or DEFAULT_TILE_SIZE)
        gpu_index = int(getattr(args, "gpu_index", None) or 0)
        return VulkanYoloBackend(
            model_path=model_path,
            input_size=input_size,
            gpu_index=gpu_index,
        )
    raise ValueError(f"Unsupported backend: {backend_name}")


# ---------------------------------------------------------------------------
# Classification, filtering helpers
# ---------------------------------------------------------------------------

def _build_priority_rank(priority_list: list[str] | None) -> dict[str, int]:
    ordered = priority_list if priority_list else PRIORITY
    return {str(name).strip().lower(): idx for idx, name in enumerate(ordered) if str(name).strip()}


def _sanitise_category(name: str) -> str:
    cleaned = _SAFE_CATEGORY_RE.sub("_", str(name).strip()).strip()
    return cleaned or "unclassified"


def filter_classes(detected: set[str], allowed: set[str], excluded: set[str]) -> set[str]:
    out: set[str] = set()
    for cls in detected:
        low = cls.strip().lower()
        if not low:
            continue
        if allowed and low not in allowed:
            continue
        if low in excluded:
            continue
        out.add(cls.strip())
    return out


def rank_detected_classes(
    detected_classes: set[str],
    rank_map: dict[str, int] | None = None,
) -> list[str]:
    if not detected_classes:
        return []
    ranks = rank_map if rank_map is not None else PRIORITY_RANK
    fallback_idx = len(ranks)
    return sorted(
        {str(c).strip() for c in detected_classes if str(c).strip()},
        key=lambda name: (ranks.get(name.lower(), fallback_idx), name.lower()),
    )


def resolve_output_categories(
    detected_classes: set[str],
    multi_mode: str = DEFAULT_MULTI_MODE,
    rank_map: dict[str, int] | None = None,
) -> list[str]:
    ordered = rank_detected_classes(detected_classes, rank_map=rank_map)
    if not ordered:
        return ["empty_or_unknown"]
    mode = (multi_mode or DEFAULT_MULTI_MODE).lower()
    if mode == "copy_each":
        return [_sanitise_category(c) for c in ordered]
    if mode == "single":
        return [_sanitise_category(ordered[0])]
    return ["+".join(_sanitise_category(c) for c in ordered)]


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_within(path: str, parent: str) -> bool:
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def make_destination(img_path: str, source_dir: str, target_folder: str) -> str:
    rel_path = os.path.relpath(img_path, source_dir)
    base_name = os.path.basename(img_path)
    relative_parent = os.path.dirname(rel_path)
    if relative_parent:
        dir_prefix = relative_parent.replace(os.sep, "__")
        stem, ext = os.path.splitext(base_name)
        new_filename = f"{stem}__{dir_prefix}{ext}"
    else:
        new_filename = base_name
    return os.path.join(target_folder, relative_parent, new_filename)


def resolve_unique_destination(dest_path: str) -> str:
    if not os.path.exists(dest_path):
        return dest_path
    stem, ext = os.path.splitext(dest_path)
    counter = 1
    while os.path.exists(f"{stem}_{counter}{ext}"):
        counter += 1
    return f"{stem}_{counter}{ext}"


# ---------------------------------------------------------------------------
# Ledger & failures CSV
# ---------------------------------------------------------------------------

LEDGER_FIELDS = [
    "timestamp", "source_path", "dest_path", "categories",
    "source_sha256", "dest_sha256", "watermarked", "metadata_embedded",
    "backend", "model", "source_creation_time", "metadata_error",
]


def _append_csv(path: str, fields: list[str], row: dict) -> None:
    p = Path(path)
    is_new = not p.exists() or p.stat().st_size == 0
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if is_new:
            w.writeheader()
        w.writerow(row)


def log_failure(log_path: str, stage: str, img_path: str, reason: str, tz_spec: str | None = None) -> None:
    _append_csv(
        log_path,
        ["timestamp", "stage", "path", "reason"],
        {
            "timestamp": _now_stamped(tz_spec).isoformat(timespec="seconds"),
            "stage": stage,
            "path": str(img_path),
            "reason": reason,
        },
    )


def safe_log_failure(log_path: str, stage: str, img_path: str, reason: str, tz_spec: str | None = None) -> None:
    try:
        log_failure(log_path, stage, img_path, reason, tz_spec=tz_spec)
    except Exception as exc:
        print(f"[log-error] Could not log {img_path}: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Image validation
# ---------------------------------------------------------------------------

def load_and_validate_image(
    path: str,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    want_pixels: bool = True,
) -> tuple[object | None, str, str, dict]:
    """Validate + (optionally) decode the image.

    Returns (img_or_None, why, category, src_exif).
    When want_pixels is False, `img` is None and the caller must not use it.

    Reuses a single Image.open() for header validation *and* EXIF extraction.
    """
    p = Path(path)
    src_exif: dict = {}
    try:
        if not p.is_file():
            return None, "not a regular file", "junk", src_exif
        size = p.stat().st_size
        if size == 0:
            return None, "empty file (0 bytes)", "junk", src_exif
        if size > max_bytes:
            return None, f"file too large ({size / 1e6:.1f} MB > {max_bytes / 1e6:.1f} MB)", "junk", src_exif
        with Image.open(p) as im:
            w, h = im.size
            if w <= 0 or h <= 0:
                return None, f"invalid header dimensions ({w}x{h})", "junk", src_exif
            if w * h > max_pixels:
                return None, f"decompression bomb ({w}x{h} = {w * h} px > {max_pixels})", "bomb", src_exif
            # Read EXIF from the handle we already have open (perf #1a)
            try:
                src_exif = _read_source_exif_from_handle(im)
            except Exception:
                src_exif = {}
            if not want_pixels:
                # Cheap decode-check without paying full cv2.imread cost (perf #1b)
                try:
                    im.load()
                except Exception as exc:
                    msg = str(exc)
                    if "bomb" in msg.lower() or "exceeds" in msg.lower():
                        return None, f"decompression bomb: {msg}", "bomb", src_exif
                    return None, f"unreadable or corrupt image: {msg}", "junk", src_exif
                return None, "ok", "ok", src_exif
        img = cv2.imread(str(p))
        if img is None or not hasattr(img, "size") or img.size == 0:
            return None, "cv2.imread returned empty or corrupt image", "junk", src_exif
        h, w = img.shape[:2]
        if w <= 0 or h <= 0:
            return None, f"invalid decoded dimensions ({w}x{h})", "junk", src_exif
        if w * h > max_pixels:
            return None, f"decompression bomb on decoded raster ({w}x{h})", "bomb", src_exif
        return img, "ok", "ok", src_exif
    except Image.DecompressionBombError as exc:
        return None, f"decompression bomb: {exc}", "bomb", src_exif
    except UnidentifiedImageError:
        return None, "unrecognised or fuzzed image format", "junk", src_exif
    except (OSError, ValueError, SyntaxError, OverflowError, cv2.error) as exc:
        msg = str(exc)
        if "bomb" in msg.lower() or "exceeds" in msg.lower():
            return None, f"decompression bomb: {msg}", "bomb", src_exif
        return None, f"unreadable or corrupt image: {msg}", "junk", src_exif


def clamp_long_edge(img, max_edge: int):
    h, w = img.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return img, long_edge
    scale = max_edge / long_edge
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    resized = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
    return resized, max(resized.shape[:2])


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def extract_class_names(detections: sv.Detections, conf_thresh: float) -> set[str]:
    if detections is None or len(detections) == 0:
        return set()
    conf = getattr(detections, "confidence", None)
    if conf is not None:
        mask = conf >= conf_thresh
        if not mask.any():
            return set()
        detections = detections[mask]
        if len(detections) == 0:
            return set()
    data = getattr(detections, "data", None) or {}
    names = data.get("class_name")
    if names is not None:
        return set(map(str, names))
    cids = getattr(detections, "class_id", None)
    if cids is not None:
        return {str(int(c)) for c in cids}
    return set()


def run_detection_pipeline(
    img, detector, slicer: sv.InferenceSlicer,
    conf_thresh: float, mode: str, tile_threshold: int, max_edge: int,
) -> set[str]:
    prepared_img, long_edge = clamp_long_edge(img, max_edge)
    can_tile = long_edge >= tile_threshold

    if mode == "resize":
        dets = detector.predict_bgr(prepared_img, conf_thresh)
        return extract_class_names(dets, conf_thresh)
    if mode == "tile":
        dets = slicer(prepared_img)
        return extract_class_names(dets, conf_thresh)
    if mode == "auto":
        dets = slicer(prepared_img) if can_tile else detector.predict_bgr(prepared_img, conf_thresh)
        return extract_class_names(dets, conf_thresh)

    # both / hybrid
    first_dets = detector.predict_bgr(prepared_img, conf_thresh)
    found = extract_class_names(first_dets, conf_thresh)
    if not found and can_tile:
        tiled_dets = slicer(prepared_img)
        found.update(extract_class_names(tiled_dets, conf_thresh))
    return found


# ---------------------------------------------------------------------------
# Standalone watermark, JPEG metadata & provenance helpers
# ---------------------------------------------------------------------------

def _gps_to_deg(coord, ref) -> float | None:
    """Convert EXIF GPS ((d,1),(m,1),(s,100)) + ref to signed decimal degrees."""
    if not coord:
        return None
    try:
        def _f(x):
            if isinstance(x, tuple) and len(x) == 2:
                num, den = x
                return float(num) / float(den) if den else 0.0
            return float(x)
        d, m, s = (_f(coord[0]), _f(coord[1]), _f(coord[2]))
        deg = d + m / 60.0 + s / 3600.0
        if ref and str(ref).upper() in {"S", "W"}:
            deg = -deg
        return round(deg, 7)
    except Exception:
        return None


def _read_source_exif_from_handle(im: Image.Image) -> dict:
    """Extract EXIF/GPS/XMP from an already-open PIL image handle."""
    out: dict = {}
    try:
        exif = im.getexif()
        if not exif:
            return out
        for tag_id, key in (
            (271, "Make"), (272, "Model"), (305, "Software"),
            (315, "Artist"), (33432, "Copyright"),
        ):
            val = exif.get(tag_id)
            if val not in (None, ""):
                out[key] = str(val).strip()
        try:
            exif_ifd = exif.get_ifd(0x8769) or {}
        except Exception:
            exif_ifd = {}
        dt_orig = exif_ifd.get(36867) or exif.get(306)
        if dt_orig:
            out["DateTimeOriginal"] = str(dt_orig).strip()
        off_orig = exif_ifd.get(36881)
        if off_orig:
            out["OffsetTimeOriginal"] = str(off_orig).strip()
        try:
            gps_ifd = exif.get_ifd(0x8825) or {}
        except Exception:
            gps_ifd = {}
        if gps_ifd:
            try:
                from PIL.ExifTags import GPSTAGS
                gps = {GPSTAGS.get(k, str(k)): v for k, v in gps_ifd.items()}
                lat = _gps_to_deg(gps.get("GPSLatitude"),
                                  gps.get("GPSLatitudeRef"))
                lon = _gps_to_deg(gps.get("GPSLongitude"),
                                  gps.get("GPSLongitudeRef"))
                if lat is not None and lon is not None:
                    out["GPSLatitude"] = lat
                    out["GPSLongitude"] = lon
            except Exception:
                pass
        info = getattr(im, "info", {}) or {}
        xmp = info.get("xmp") or info.get("XML:com.adobe.xmp")
        if xmp:
            if isinstance(xmp, bytes):
                xmp = xmp.decode("utf-8", "replace")
            for tag, label in (
                ("dc:creator", "xmp_creator"),
                ("xmp:CreatorTool", "xmp_creator_tool"),
                ("photoshop:Headline", "xmp_headline"),
                ("dc:description", "xmp_description"),
            ):
                m = re.search(
                    rf"<{re.escape(tag)}[^>]*>(.*?)</{re.escape(tag)}>",
                    xmp, re.DOTALL,
                )
                if m:
                    out[label] = re.sub(r"<[^>]+>", "", m.group(1)).strip()
        if info.get("icc_profile"):
            out["has_icc_profile"] = True
    except Exception:
        pass
    return out


def _read_source_exif(src_path: str) -> dict:
    """Path-based variant, kept for callers that don't already have a handle."""
    try:
        with Image.open(src_path) as im:
            return _read_source_exif_from_handle(im)
    except Exception:
        return {}


def _collect_origin_context(forensics_cfg: dict) -> dict:
    try:
        user = getpass.getuser()
    except Exception:
        user = os.environ.get("USER", "")
    ctx: dict = {
        "hostname": socket.gethostname(),
        "fqdn": socket.getfqdn(),
        "username": user,
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    origin = forensics_cfg.get("origin") if isinstance(forensics_cfg.get("origin"), dict) else {}
    for key in ("site", "operator", "location"):
        val = origin.get(key)
        if isinstance(val, str) and val.strip():
            ctx[f"origin_{key}"] = val.strip()
    return ctx


def _build_sort_meta(
    src_path: str, dest_path: str, categories: list[str],
    stamp: str, tz_spec: str | None, origin: dict,
    backend: str, model: str, src_creation_time: str,
    src_exif: dict | None = None,
    detection_meta: dict | None = None,
) -> dict:
    src_exif = src_exif or {}
    detection_meta = detection_meta or {}

    when = src_exif.get("DateTimeOriginal") or src_creation_time
    tz_origin = src_exif.get("OffsetTimeOriginal") or str(_resolve_tzinfo(tz_spec))

    meta = {
        "software": "Bipod",
        "brand": "Bipod",
        "software_version": "standalone",
        "event_id": "",
        "source_filename": os.path.basename(src_path),
        "source_relpath": src_path,
        "source_creation_time": when,
        "source_creation_time_utc": detection_meta.get("source_creation_time_utc", "unknown"),
        "source_creation_timezone": tz_origin,
        "source_creation_source": "exif_datetimeoriginal" if src_exif.get("DateTimeOriginal") else "filesystem",
        "source_video_sha256": "",
        "detection_timestamp": detection_meta.get("detection_timestamp", "00:00:00.00"),
        "detection_timestamp_sec": float(detection_meta.get("detection_timestamp_sec", 0.0)),
        "processing_timestamp": stamp,
        "processing_timezone": str(_resolve_tzinfo(tz_spec)),
        "detection_class": ",".join(categories),
        "track_id": int(detection_meta.get("track_id", 0)),
        "confidence": float(detection_meta.get("confidence", 1.0)),
        "backend": backend,
        "device": detection_meta.get("device", "AUTO"),
        "model": model,
        "precision": detection_meta.get("precision", "unknown"),
        "model_input_size": detection_meta.get("model_input_size", "unknown"),
        "snapshot_dimensions": detection_meta.get("snapshot_dimensions", "unknown"),
        "processor_hostname": origin.get("hostname", ""),
        "processor_fqdn": origin.get("fqdn", ""),
        "processor_username": origin.get("username", ""),
        "processor_system": origin.get("system", ""),
        "processor_release": origin.get("release", ""),
        "processor_machine": origin.get("machine", ""),
        "processor_python": origin.get("python", ""),
        "origin_site": origin.get("origin_site", ""),
        "origin_operator": origin.get("origin_operator", ""),
        "origin_location": origin.get("origin_location", ""),
        "source_exif_make": src_exif.get("Make", ""),
        "source_exif_model": src_exif.get("Model", ""),
        "source_exif_software": src_exif.get("Software", ""),
        "source_exif_artist": src_exif.get("Artist", ""),
        "source_exif_copyright": src_exif.get("Copyright", ""),
        "source_exif_datetime_original": src_exif.get("DateTimeOriginal", ""),
        "source_exif_offset_time_original": src_exif.get("OffsetTimeOriginal", ""),
        "source_gps_latitude": src_exif.get("GPSLatitude", None),
        "source_gps_longitude": src_exif.get("GPSLongitude", None),
        "source_xmp_creator": src_exif.get("xmp_creator", ""),
        "source_xmp_creator_tool": src_exif.get("xmp_creator_tool", ""),
        "source_xmp_headline": src_exif.get("xmp_headline", ""),
        "source_xmp_description": src_exif.get("xmp_description", ""),
    }
    return meta


def _apply_watermark_bgr(img_bgr: np.ndarray, meta: dict, fcfg: StandaloneForensicConfig) -> np.ndarray:
    """Render a clean corner stamp onto a BGR image without external modules."""
    alpha = fcfg.watermark_transparency
    if alpha <= 0.0 or img_bgr is None or img_bgr.size == 0:
        return img_bgr

    h, w = img_bgr.shape[:2]
    compact_mode = fcfg.watermark_compact
    if compact_mode == "auto":
        is_compact = min(w, h) < 480
    else:
        is_compact = bool(compact_mode)

    cls_str = meta.get("detection_class") or "unknown"
    stamp_str = meta.get("processing_timestamp") or ""
    if is_compact:
        lines = [f"Bipod | {cls_str}", stamp_str]
    else:
        lines = [
            f"Bipod | {cls_str}",
            f"Src: {meta.get('source_filename', '')}",
            f"Time: {stamp_str}",
        ]
    lines = [ln for ln in lines if ln.strip()]
    if not lines:
        return img_bgr

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    pad_x = 8
    pad_y = 5
    line_gap = 3
    measured = []
    max_line_w = 0
    total_h = 0
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        lw = max(1, bbox[2] - bbox[0])
        lh = max(10, bbox[3] - bbox[1])
        measured.append((ln, lw, lh))
        max_line_w = max(max_line_w, lw)
        total_h += lh

    total_h += line_gap * max(0, len(measured) - 1)
    box_w = min(w - 8, max_line_w + pad_x * 2)
    box_h = min(h - 8, total_h + pad_y * 2)
    margin = 8

    pos = (fcfg.watermark_position or "bottom_left").lower()
    if pos == "top_left":
        x0, y0 = margin, margin
    elif pos == "top_right":
        x0, y0 = max(margin, w - box_w - margin), margin
    elif pos == "bottom_right":
        x0, y0 = max(margin, w - box_w - margin), max(margin, h - box_h - margin)
    else:
        x0, y0 = margin, max(margin, h - box_h - margin)

    x1 = min(w, x0 + box_w)
    y1 = min(h, y0 + box_h)
    bg_alpha = int(round(alpha * 185))
    draw.rectangle([x0, y0, x1, y1], fill=(15, 18, 22, bg_alpha))

    cur_y = y0 + pad_y
    for ln, _lw, lh in measured:
        if cur_y + lh > y1:
            break
        draw.text((x0 + pad_x, cur_y), ln, fill=(245, 248, 250, 255), font=font)
        cur_y += lh + line_gap

    combined = Image.alpha_composite(pil_img.convert("RGBA"), overlay).convert("RGB")
    return cv2.cvtColor(np.array(combined), cv2.COLOR_RGB2BGR)


# JPEG markers that carry metadata we want to preserve from the source
# APP0=JFIF, APP1=EXIF/XMP, APP2=ICC, APP13=IPTC/Photoshop, APP14=Adobe, APP15=JPEG
_JPEG_METADATA_MARKERS = {
    0xE0, 0xE1, 0xE2, 0xED, 0xEE, 0xEF,
}
_JPEG_SINGLETON_MARKERS = {0xE0}


def _split_jpeg_segments(data: bytes):
    """Split a JPEG into (marker, payload) pairs, stopping at SOS.
    Returns (header_segments, stop_marker, scan_bytes)."""
    if not data or data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    segs: list[tuple[int, bytes]] = []
    i = 2
    n = len(data)
    while i < n - 1:
        if data[i] != 0xFF:
            raise ValueError(f"expected marker at offset {i}")
        while i < n - 1 and data[i + 1] == 0xFF:
            i += 1
        marker = data[i + 1]
        i += 2
        if marker == 0xD8:
            continue
        if marker in (0xD9, 0xDA):
            return segs, marker, data[i - 2:]
        if 0xD0 <= marker <= 0xD7:
            segs.append((marker, b""))
            continue
        if i + 2 > n:
            raise ValueError("truncated segment length")
        seg_len = (data[i] << 8) | data[i + 1]
        if seg_len < 2 or i + seg_len > n:
            raise ValueError(f"bad segment length {seg_len} at {i}")
        segs.append((marker, data[i + 2:i + seg_len]))
        i += seg_len
    raise ValueError("no SOS found")


def _emit_segment(marker: int, payload: bytes) -> bytes:
    return bytes([0xFF, marker]) + (len(payload) + 2).to_bytes(2, "big") + payload


def _patch_source_exif_segment(
    src_segs: list[tuple[int, bytes]], extra_payload: str,
) -> bytes | None:
    """Find the source's APP1 EXIF segment, decode it, patch ImageDescription
    (270) and Software (305) with our payload, re-encode as a fresh APP1.
    Every other EXIF tag (Make, Model, DateTimeOriginal, GPS IFD, Artist,
    Copyright, etc.) survives untouched."""
    exif_payload = None
    for marker, payload in src_segs:
        if marker == 0xE1 and payload[:6] == b"Exif\x00\x00":
            exif_payload = payload
            break
    if exif_payload is None:
        return None
    try:
        exif = Image.Exif()
        exif.load(exif_payload)
        exif[270] = extra_payload
        exif[305] = "Bipod (standalone)"
        new_bytes = exif.tobytes()
        if not new_bytes.startswith(b"Exif\x00\x00"):
            new_bytes = b"Exif\x00\x00" + new_bytes
        return _emit_segment(0xE1, new_bytes)
    except Exception:
        return _emit_segment(0xE1, exif_payload)


def _merge_via_pillow(source_path: str, target_bytes: bytes, extra_payload: str) -> bytes:
    """Fallback for non-JPEG sources (PNG/TIFF/WebP). Re-save the target using
    Pillow with the source's EXIF/ICC if Pillow can read it."""
    try:
        from io import BytesIO
        with Image.open(source_path) as src:
            src_exif = src.getexif()
            if not src_exif:
                return target_bytes
            src_exif[270] = extra_payload
            src_exif[305] = "Bipod (standalone)"
            with Image.open(BytesIO(target_bytes)) as tgt:
                out = BytesIO()
                save_kwargs = {"format": "JPEG", "quality": "keep"}
                if src_exif:
                    save_kwargs["exif"] = src_exif.tobytes()
                icc = getattr(src, "info", {}).get("icc_profile")
                if icc:
                    save_kwargs["icc_profile"] = icc
                tgt.save(out, **save_kwargs)
                return out.getvalue()
    except Exception:
        return target_bytes


def _merge_jpeg_segments(
    source_path: str, target_bytes: bytes, extra_exif_payload: str,
) -> bytes:
    """Take a freshly-encoded (metadata-less) JPEG and merge in the source
    image's APPn metadata segments (EXIF, XMP, ICC, IPTC, Adobe). Preserves
    every original tag because we splice the source's APPn segments
    wholesale, patching only ImageDescription (270) and Software (305)."""
    tgt_segs, _tgt_stop, tgt_scan = _split_jpeg_segments(target_bytes)
    try:
        with open(source_path, "rb") as f:
            src_bytes = f.read()
    except OSError:
        return target_bytes
    try:
        src_segs, _src_stop, _src_scan = _split_jpeg_segments(src_bytes)
    except ValueError:
        return _merge_via_pillow(source_path, target_bytes, extra_exif_payload)

    tgt_markers = {m for m, _ in tgt_segs}
    carry: list[tuple[int, bytes]] = []
    for marker, payload in src_segs:
        if marker in _JPEG_METADATA_MARKERS:
            if marker in _JPEG_SINGLETON_MARKERS and marker in tgt_markers:
                continue
            carry.append((marker, payload))

    patched_exif_seg = _patch_source_exif_segment(src_segs, extra_exif_payload)

    out = bytearray(b"\xff\xd8")
    emitted_exif = False

    for marker, payload in tgt_segs:
        if marker == 0xE0:
            out += _emit_segment(marker, payload)

    if patched_exif_seg is not None:
        out += patched_exif_seg
        emitted_exif = True
    else:
        for marker, payload in carry:
            if marker == 0xE1 and payload[:6] == b"Exif\x00\x00":
                out += _emit_segment(marker, payload)
                emitted_exif = True
                break

    for marker, payload in carry:
        if marker == 0xE1 and emitted_exif and payload[:6] == b"Exif\x00\x00":
            continue
        if marker == 0xE0:
            continue
        out += _emit_segment(marker, payload)

    for marker, payload in tgt_segs:
        if marker == 0xE0:
            continue
        if marker in _JPEG_METADATA_MARKERS and marker != 0xE1:
            continue
        if marker == 0xE1 and emitted_exif:
            continue
        out += _emit_segment(marker, payload)

    out += tgt_scan
    return bytes(out)


def _inject_jpeg_metadata(
    jpeg_bytes: bytes, meta: dict, source_path: str | None = None,
) -> tuple[bytes, str | None]:
    """Embed structured provenance JSON into a JPEG, preserving every metadata
    segment from the source image. Returns (new_bytes, error_str_or_None)."""
    payload = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    if len(payload.encode("utf-8")) > 60000:
        payload = payload[:58000]

    try:
        if source_path is not None and Path(source_path).is_file():
            merged = _merge_jpeg_segments(source_path, jpeg_bytes, payload)
            return merged, None
        from io import BytesIO
        with Image.open(BytesIO(jpeg_bytes)) as im:
            exif = im.getexif()
            exif[270] = payload
            exif[305] = f"{meta.get('software', 'Bipod')} ({meta.get('backend', '')})"
            out = BytesIO()
            save_kwargs = {"format": "JPEG", "quality": "keep"}
            if exif:
                save_kwargs["exif"] = exif.tobytes()
            icc = getattr(im, "info", {}).get("icc_profile")
            if icc:
                save_kwargs["icc_profile"] = icc
            im.save(out, **save_kwargs)
            return out.getvalue(), None
    except Exception as exc:
        return jpeg_bytes, f"{type(exc).__name__}: {exc}"


def write_sorted_image(
    src_path: str,
    dest_path: str,
    categories: list[str],
    tz_spec: str | None,
    forensics_cfg: dict,
    fcfg: StandaloneForensicConfig | None,
    img_bgr,
    backend_name: str,
    model_path: str,
    origin: dict,
    detection_meta: dict | None = None,
    src_exif: dict | None = None,
) -> dict:
    """
    Write the sorted output. When watermark is enabled, re-encode with the
    watermark. Otherwise copy bytes losslessly. Then merge source EXIF/GPS/
    XMP/IPTC/ICC and embed our JSON provenance (ImageDescription). Finally
    optionally hash the result.

    `src_exif` may be pre-supplied by the caller (from load_and_validate_image)
    to avoid re-opening the source file.
    """
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    enabled = bool(forensics_cfg.get("enabled", False))
    sort_enabled = enabled and bool(forensics_cfg.get("sort_enabled", False))
    want_meta = sort_enabled and bool(
        forensics_cfg.get("jpeg_metadata_enabled",
                          forensics_cfg.get("embed_container_metadata", True))
    )
    want_hash = sort_enabled and bool(
        forensics_cfg.get("sha256_snapshot_enabled",
                          forensics_cfg.get("sha256_enabled", True))
    )
    want_watermark = bool(fcfg is not None and fcfg.watermark_enabled)

    try:
        src_creation_time = datetime.fromtimestamp(
            os.path.getmtime(src_path), _resolve_tzinfo(tz_spec)
        ).isoformat(timespec="seconds")
    except Exception:
        src_creation_time = "unknown"

    stamp = _now_stamped(tz_spec).isoformat(timespec="seconds")
    src_sha = ""
    if want_hash:
        try:
            src_sha = sha256_file(src_path)
        except Exception:
            src_sha = ""

    if src_exif is None:
        src_exif = _read_source_exif(src_path)
    dm = dict(detection_meta or {})
    if img_bgr is not None and hasattr(img_bgr, "shape"):
        dm.setdefault("snapshot_dimensions", f"{img_bgr.shape[1]}x{img_bgr.shape[0]}")
    if backend_name:
        dm.setdefault("device", "AUTO")
        dm.setdefault("precision", "fp16" if "fp16" in model_path.lower() else "unknown")

    meta = _build_sort_meta(
        src_path, dest_path, categories, stamp, tz_spec, origin,
        backend_name, model_path, src_creation_time,
        src_exif=src_exif,
        detection_meta=dm,
    )

    watermarked = False
    metadata_embedded = False
    metadata_error: str | None = None

    if want_watermark and img_bgr is not None:
        try:
            wm_img = _apply_watermark_bgr(img_bgr, meta, fcfg)
            q = fcfg.jpeg_quality if fcfg is not None else 92
            ok, buf = cv2.imencode(".jpg", wm_img, [cv2.IMWRITE_JPEG_QUALITY, q])
            if not ok:
                raise RuntimeError("cv2.imencode failed")
            with open(dest_path, "wb") as f:
                f.write(buf.tobytes())
            watermarked = True
            if Path(dest_path).suffix.lower() not in JPEG_EXTENSIONS:
                new_dest = os.path.splitext(dest_path)[0] + ".jpg"
                os.replace(dest_path, new_dest)
                dest_path = new_dest
        except Exception as exc:
            print(f"\n[watermark-warn] {src_path}: {exc}", file=sys.stderr)
            shutil.copy2(src_path, dest_path)
    else:
        shutil.copy2(src_path, dest_path)

    if want_meta and Path(dest_path).suffix.lower() in JPEG_EXTENSIONS:
        try:
            raw_bytes = Path(dest_path).read_bytes()
            injected, err = _inject_jpeg_metadata(raw_bytes, meta, source_path=src_path)
            if err:
                metadata_error = err
                print(f"\n[metadata-warn] {dest_path}: {err}", file=sys.stderr)
            if injected != raw_bytes:
                tmp = dest_path + ".meta.tmp"
                with open(tmp, "wb") as f:
                    f.write(injected)
                os.replace(tmp, dest_path)
                metadata_embedded = True
        except Exception as exc:
            metadata_error = f"{type(exc).__name__}: {exc}"
            print(f"\n[metadata-warn] {dest_path}: {exc}", file=sys.stderr)
            try:
                if os.path.exists(dest_path + ".meta.tmp"):
                    os.remove(dest_path + ".meta.tmp")
            except OSError:
                pass

    dest_sha = ""
    if want_hash:
        try:
            # Perf #3: hash what we already have in memory rather than re-reading
            if metadata_embedded or watermarked:
                dest_sha = hashlib.sha256(injected).hexdigest()
            elif not watermarked and not metadata_embedded and src_sha:
                # Verbatim copy — dest bytes identical to source bytes
                dest_sha = src_sha
            else:
                dest_sha = sha256_file(dest_path)
        except Exception:
            dest_sha = ""

    return {
        "dest_path": dest_path,
        "src_sha256": src_sha,
        "dest_sha256": dest_sha,
        "watermarked": watermarked,
        "metadata_embedded": metadata_embedded,
        "metadata_error": metadata_error,
        "stamp": stamp,
        "src_creation_time": src_creation_time,
        "src_exif": src_exif,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    try:
        cfg_data = load_config_settings(args.config)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    conf_thresh = args.conf if args.conf is not None else (
        cfg_data["confidence"] if cfg_data["confidence"] is not None else DEFAULT_CONF
    )
    if not 0.0 <= conf_thresh <= 1.0:
        print("Error: confidence threshold must be between 0.0 and 1.0.", file=sys.stderr)
        return 2

    tile_size = args.tile_size if args.tile_size is not None else (
        cfg_data["tile_size"] if cfg_data["tile_size"] is not None else DEFAULT_TILE_SIZE
    )
    args.tile_size = tile_size
    tile_overlap = args.tile_overlap if args.tile_overlap is not None else (
        cfg_data["tile_overlap"] if cfg_data["tile_overlap"] is not None else DEFAULT_TILE_OVERLAP
    )
    tile_threshold = args.tile_threshold if args.tile_threshold is not None else (
        cfg_data["tile_threshold"] if cfg_data["tile_threshold"] is not None else DEFAULT_TILE_THRESHOLD
    )
    max_edge = args.max_edge if args.max_edge is not None else DEFAULT_MAX_EDGE

    if tile_size <= 0:
        print("Error: tile_size must be positive.", file=sys.stderr)
        return 2
    if tile_threshold < 0:
        print("Error: tile_threshold must be >= 0.", file=sys.stderr)
        return 2
    if not 0 <= tile_overlap < tile_size:
        print("Error: tile_overlap must be >= 0 and smaller than tile_size.", file=sys.stderr)
        return 2

    cfg_model_path = cfg_data["model_path"]
    cfg_used = cfg_data["config_path"]
    rank_map = _build_priority_rank(cfg_data["priority"])
    multi_mode = cfg_data["multi_mode"] or args.multi_mode or DEFAULT_MULTI_MODE
    allowed_classes = cfg_data["classes"]
    excluded_classes = cfg_data["exclude"]
    tz_spec = cfg_data["timezone"]
    forensics_cfg = cfg_data["forensics"]

    device = args.device if args.device is not None else (
        cfg_data["device"] if cfg_data["device"] else DEFAULT_DEVICE
    )
    args.device = device
    gpu_index = args.gpu_index if args.gpu_index is not None else (
        cfg_data["gpu_index"] if cfg_data.get("gpu_index") is not None else 0
    )
    args.gpu_index = int(gpu_index)

    model_source = "cli"
    if args.model is not None and str(args.model).strip() != "":
        raw_model = os.path.abspath(os.path.expandvars(os.path.expanduser(args.model)))
    elif cfg_model_path is not None:
        raw_model = cfg_model_path
        model_source = f"config ({cfg_used})"
    else:
        print(
            f"Error: no model specified via --model/-m and no 'detection.model' found in "
            f"{cfg_used or DEFAULT_CONFIG}.",
            file=sys.stderr,
        )
        return 2

    source_dir = os.path.abspath(os.path.expandvars(os.path.expanduser(args.input)))
    output_root = os.path.abspath(os.path.expandvars(os.path.expanduser(args.output)))
    model_path = raw_model

    if is_within(output_root, source_dir):
        print(
            "Error: output directory cannot contain the input directory or be the same directory.",
            file=sys.stderr,
        )
        return 2
    if not os.path.isdir(source_dir):
        print(f"Error: source directory does not exist: {source_dir}", file=sys.stderr)
        return 1
    if not os.path.exists(model_path):
        print(f"Error: model path not found: {model_path}", file=sys.stderr)
        return 1

    requested_backend = args.backend
    if requested_backend == "auto" and cfg_data.get("backend"):
        requested_backend = cfg_data["backend"]
        print(f"--> Backend from config: {requested_backend}")
    try:
        backend_name = resolve_backend(requested_backend, model_path)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if backend_name == "rtx":
        try:
            resolved = resolve_rtx_engine(model_path)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if resolved != model_path:
            print(f"--> Resolved rtx engine: {resolved}")
            model_path = resolved

    gpu_suffix = f" | gpu_index={args.gpu_index}" if backend_name == "vulkan" else ""
    print(
        f"--> Backend '{backend_name}' | model [{model_source}]: {model_path} "
        f"| tile_size={tile_size} | conf={conf_thresh:.2f} | multi_mode={multi_mode}"
        f"{gpu_suffix}"
    )

    fcfg = build_forensic_config(forensics_cfg) if forensics_cfg else StandaloneForensicConfig()
    if args.watermark is not None:
        fcfg.watermark_enabled = bool(args.watermark)
    if args.watermark_position is not None:
        fcfg.watermark_position = args.watermark_position
    if args.watermark_compact is not None:
        fcfg.watermark_compact = (
            "auto" if args.watermark_compact == "auto"
            else (args.watermark_compact == "true")
        )
    if args.no_snapshot_hash:
        fcfg.snapshot_hash_enabled = False
    fcfg.jpeg_metadata_enabled = True
    fcfg.processor_metadata_enabled = True

    forensic_enabled = bool(forensics_cfg.get("enabled", False))
    if forensic_enabled:
        print(
            f"--> Forensics: watermark={fcfg.watermark_enabled} "
            f"({fcfg.watermark_position}), "
            f"meta={'on' if forensics_cfg.get('jpeg_metadata_enabled', True) else 'off'}, "
            f"sha256={'on' if forensics_cfg.get('sha256_enabled', True) else 'off'}"
        )

    origin_ctx = _collect_origin_context(forensics_cfg) if forensic_enabled else {}

    detector = None
    try:
        detector = build_backend(backend_name, model_path, args)
    except Exception as exc:
        print(f"Error: could not initialize '{backend_name}' backend: {exc}", file=sys.stderr)
        return 1

    slicer = sv.InferenceSlicer(
        callback=lambda tile_bgr: detector.predict_bgr(tile_bgr, conf_thresh),
        slice_wh=(tile_size, tile_size),
        overlap_wh=(tile_overlap, tile_overlap),
        overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION,
    )

    try:
        print(f"--> Scanning images in {source_dir}...")
        all_image_paths: list[str] = []
        for root, dirs, files in os.walk(source_dir):
            dirs[:] = [
                d for d in dirs
                if not d.startswith(".")
                and not is_within(os.path.join(root, d), output_root)
            ]
            for filename in files:
                if os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS:
                    all_image_paths.append(os.path.join(root, filename))

        all_image_paths.sort()
        total_scanned = len(all_image_paths)
        print(f"--> Found {total_scanned} images to analyze and sort.")
        if total_scanned == 0:
            return 0

        log_path = os.path.join(output_root, "failures.csv")
        ledger_path = os.path.join(output_root, "sorted_ledger.csv")
        summary_path = os.path.join(output_root, "run_summary.txt")

        run_stamp = _now_stamped(tz_spec).isoformat()
        manifest_stamp = run_stamp.replace(":", "-").replace(".", "_")
        manifest_path = os.path.join(
            output_root, f"sorted_forensics_{manifest_stamp}.json"
        )

        if not args.dry_run:
            os.makedirs(output_root, exist_ok=True)
            os.makedirs(os.path.join(output_root, "empty_or_unknown"), exist_ok=True)

        class_counts: Counter[str] = Counter()
        manifest_records: list[dict] = []
        images_with_detections = 0
        decompression_bomb_count = 0
        junk_image_count = 0
        inference_fail_count = 0
        copy_fail_count = 0
        last_update = time.time()

        # Perf #1b: only decode pixels when we actually need them
        want_pixels = bool(fcfg.watermark_enabled)
        # Perf #4: in-run destination tracker to avoid O(n^2) exists() scans
        used_dests: set[str] = set()

        # Perf #8: buffer ledger rows; flush in batches and at end
        ledger_buffer: list[dict] = []
        LEDGER_BATCH = 200

        def _flush_ledger_buffer() -> None:
            if not ledger_buffer:
                return
            try:
                p = Path(ledger_path)
                is_new = not p.exists() or p.stat().st_size == 0
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS, extrasaction="ignore")
                    if is_new:
                        w.writeheader()
                    w.writerows(ledger_buffer)
            finally:
                ledger_buffer.clear()

        pbar = tqdm(all_image_paths, desc=f"Sorting ({backend_name})", unit="img")
        for img_path in pbar:
            img, why, category, src_exif = load_and_validate_image(
                img_path, want_pixels=want_pixels
            )
            if why != "ok":
                if category == "bomb":
                    decompression_bomb_count += 1
                    stage = "decompression_bomb"
                else:
                    junk_image_count += 1
                    stage = "validate"
                print(f"\n[skip:{stage}] {img_path}: {why}", file=sys.stderr)
                if not args.dry_run:
                    safe_log_failure(log_path, stage, img_path, why, tz_spec=tz_spec)
                continue

            if img is None:
                img = cv2.imread(img_path)
                if img is None or not hasattr(img, "size") or img.size == 0:
                    junk_image_count += 1
                    why = "cv2.imread returned empty or corrupt image"
                    print(f"\n[skip:validate] {img_path}: {why}", file=sys.stderr)
                    if not args.dry_run:
                        safe_log_failure(log_path, "validate", img_path, why, tz_spec=tz_spec)
                    continue

            try:
                raw_classes = run_detection_pipeline(
                    img=img, detector=detector, slicer=slicer,
                    conf_thresh=conf_thresh, mode=args.mode,
                    tile_threshold=tile_threshold, max_edge=max_edge,
                )
                detected_classes = filter_classes(raw_classes, allowed_classes, excluded_classes)
            except Exception as exc:
                inference_fail_count += 1
                print(f"\n[skip:inference] {img_path}: {exc}", file=sys.stderr)
                if not args.dry_run:
                    safe_log_failure(log_path, "inference", img_path, str(exc), tz_spec=tz_spec)
                continue

            if detected_classes:
                images_with_detections += 1
            categories = resolve_output_categories(
                detected_classes=detected_classes,
                multi_mode=multi_mode,
                rank_map=rank_map,
            )

            any_copied = False
            for cat_name in categories:
                target_folder = os.path.join(output_root, cat_name)
                base_dest = make_destination(img_path, source_dir, target_folder)
                # Perf #4: consult the in-run set first to skip exists() storms
                if base_dest in used_dests or os.path.exists(base_dest):
                    stem, ext = os.path.splitext(base_dest)
                    counter = 1
                    while f"{stem}_{counter}{ext}" in used_dests or os.path.exists(f"{stem}_{counter}{ext}"):
                        counter += 1
                    dest_path = f"{stem}_{counter}{ext}"
                else:
                    dest_path = base_dest
                used_dests.add(dest_path)

                if args.dry_run:
                    print(f"\n[dry-run] {img_path} -> {dest_path}")
                    class_counts[cat_name] += 1
                    any_copied = True
                    continue

                try:
                    result = write_sorted_image(
                        src_path=img_path,
                        dest_path=dest_path,
                        categories=categories,
                        tz_spec=tz_spec,
                        forensics_cfg=forensics_cfg,
                        fcfg=fcfg if forensic_enabled else None,
                        img_bgr=img if fcfg.watermark_enabled else None,
                        backend_name=backend_name,
                        model_path=model_path,
                        origin=origin_ctx,
                        src_exif=src_exif,
                    )
                    final_dest = result["dest_path"]
                    if forensic_enabled:
                        ledger_row = {
                            "timestamp": result["stamp"],
                            "source_path": img_path,
                            "dest_path": final_dest,
                            "categories": ",".join(categories),
                            "source_sha256": result["src_sha256"],
                            "dest_sha256": result["dest_sha256"],
                            "watermarked": result["watermarked"],
                            "metadata_embedded": result["metadata_embedded"],
                            "backend": backend_name,
                            "model": model_path,
                            "source_creation_time": result["src_creation_time"],
                        }
                        if result.get("metadata_error"):
                            ledger_row["metadata_error"] = result["metadata_error"]
                        ledger_buffer.append(ledger_row)
                        if len(ledger_buffer) >= LEDGER_BATCH:
                            _flush_ledger_buffer()
                        if bool(forensics_cfg.get("write_sidecar", True)):
                            manifest_records.append({
                                "timestamp": result["stamp"],
                                "dest_path": final_dest,
                                "source_path": img_path,
                                "categories": categories,
                                "source_sha256": result["src_sha256"],
                                "dest_sha256": result["dest_sha256"],
                                "watermarked": result["watermarked"],
                                "metadata_embedded": result["metadata_embedded"],
                                "origin": origin_ctx,
                            })
                    class_counts[cat_name] += 1
                    any_copied = True
                except Exception as exc:
                    copy_fail_count += 1
                    print(f"\n[copy-fail] {img_path} -> {dest_path}: {exc}", file=sys.stderr)
                    safe_log_failure(log_path, "copy", img_path, str(exc), tz_spec=tz_spec)

            if not any_copied:
                continue

            if time.time() - last_update > 0.5:
                top_classes = ", ".join(
                    f"{name}:{count}" for name, count in class_counts.most_common(3)
                )
                pbar.set_postfix_str(top_classes)
                last_update = time.time()

        total_skipped = (
            decompression_bomb_count + junk_image_count
            + inference_fail_count + copy_fail_count
        )

        print("\n-- Class summary --")
        for name, count in class_counts.most_common():
            print(f"  {name:20s} {count}")

        print("\n-- Resilience & skip summary --")
        print(f"  decompression_bombs  {decompression_bomb_count}")
        print(f"  junk_or_bad_images   {junk_image_count}")
        print(f"  inference_failures   {inference_fail_count}")
        print(f"  copy_failures        {copy_fail_count}")

        # Perf #8: flush any buffered ledger rows before reporting
        if not args.dry_run:
            _flush_ledger_buffer()

        if args.dry_run:
            print("\nDry run complete. No files were written.")
        else:
            if manifest_records:
                with open(manifest_path, "w", encoding="utf-8") as mf:
                    json.dump(
                        {
                            "generated_at": run_stamp,
                            "backend": backend_name,
                            "model": model_path,
                            "entries": manifest_records,
                        },
                        mf,
                        indent=2,
                    )
                print(f"\nForensic manifest saved to: {manifest_path}")
            if forensic_enabled:
                print(f"Forensic ledger appended to: {ledger_path}")

            with open(summary_path, "w", encoding="utf-8") as f:
                f.write(f"Batch Run Summary: {run_stamp}\n")
                f.write(f"Backend: {backend_name} (requested: {requested_backend})\n")
                f.write(f"Device: {args.device if backend_name == 'ov' else 'default'}\n")
                f.write(f"Model: {model_path} (source: {model_source})\n")
                f.write(f"Tile Size: {tile_size}\n")
                f.write(f"Confidence Threshold: {conf_thresh}\n")
                f.write(f"Multi-Category Mode: {multi_mode}\n")
                f.write(f"Input Directory: {source_dir}\n")
                f.write(f"Output Directory: {output_root}\n")
                f.write(f"Forensics: {'enabled' if forensic_enabled else 'disabled'}\n")
                if forensic_enabled:
                    f.write(f"  watermark: {fcfg.watermark_enabled} ({fcfg.watermark_position})\n")
                    f.write(f"  metadata:  {forensics_cfg.get('jpeg_metadata_enabled', True)}\n")
                    f.write(f"  sha256:    {forensics_cfg.get('sha256_enabled', True)}\n")
                f.write(f"Total Images Scanned: {total_scanned}\n")
                f.write(f"Images Sorted (with Detections): {images_with_detections}\n")
                f.write(f"Images Sorted (empty_or_unknown): {class_counts['empty_or_unknown']}\n")
                f.write(f"Decompression Bombs Rejected: {decompression_bomb_count}\n")
                f.write(f"Junk / Corrupt Images Skipped: {junk_image_count}\n")
                f.write(f"Inference Failures: {inference_fail_count}\n")
                f.write(f"Copy Failures: {copy_fail_count}\n")
                f.write(f"Total Skipped / Failed: {total_skipped}\n\n")
                f.write("Detected Classes:\n")
                for name, count in class_counts.most_common():
                    if name != "empty_or_unknown":
                        f.write(f"  - {name}: {count}\n")
            print(f"\nRun summary saved to: {summary_path}")
            print(f"All done! Your files are in: {output_root}")

        return 0
    finally:
        if detector is not None:
            try:
                detector.close()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
