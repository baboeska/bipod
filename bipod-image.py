#!/usr/bin/env python3
"""
Unified Bipod Image Batch Sorter (`bipod_image.py`)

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
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from zoneinfo import ZoneInfo

import cv2
from PIL import Image, UnidentifiedImageError
import supervision as sv
from tqdm import tqdm

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

try:
    import bipod_forensic as fmod
except ImportError:  # pragma: no cover
    fmod = None  # type: ignore[assignment]

# --- DEFAULT CONFIGURATION ---
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = "bipod-config.yaml"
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

DEFAULT_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_PIXELS = 100_000_000

PRIORITY: list[str] = [
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
    "train",
    "boat",
    "cow",
    "sheep",
    "horse",
    "bird",
    "dog",
    "cat",
]
PRIORITY_RANK: dict[str, int] = {name.lower(): idx for idx, name in enumerate(PRIORITY)}

_SAFE_CATEGORY_RE = re.compile(r"[^a-z0-9+ _\-]", re.IGNORECASE)

IMAGE_EXTENSIONS: set[str] = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

Image.MAX_IMAGE_PIXELS = DEFAULT_MAX_PIXELS * 2


# --- TIMEZONE & CONFIG HELPERS ---

def _resolve_tzinfo(tz_spec: str | None):
    """Best-effort timezone resolution from IANA name or POSIX TZ string."""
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


def _extract_priority_list(data: dict) -> list[str] | None:
    sections = [
        data,
        data.get("detection") if isinstance(data.get("detection"), dict) else {},
        data.get("sorting") if isinstance(data.get("sorting"), dict) else {},
        data.get("recording") if isinstance(data.get("recording"), dict) else {},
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
    sections = [
        data.get("sorting") if isinstance(data.get("sorting"), dict) else {},
        data.get("detection") if isinstance(data.get("detection"), dict) else {},
        data,
    ]
    for sec in sections:
        for key in ("multi_category_mode", "multi_category"):
            val = sec.get(key)
            if isinstance(val, str) and val.strip():
                norm = val.strip().lower()
                if norm in {"combine", "copy_each", "single"}:
                    return norm
    return None


def _extract_int_setting(data: dict, keys: tuple[str, ...]) -> int | None:
    sections = [
        data.get("detection") if isinstance(data.get("detection"), dict) else {},
        data.get("sorting") if isinstance(data.get("sorting"), dict) else {},
        data,
    ]
    for sec in sections:
        for key in keys:
            val = sec.get(key)
            if val is not None and str(val).strip() != "":
                return int(val)
    return None


def load_config_settings(config_arg: str | None) -> dict:
    """Load model, confidence, tile_size, class filters, timezone, priority, and forensics from YAML."""
    result = {
        "model_path": None,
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

    det = data.get("detection")
    if isinstance(det, dict):
        if not classes:
            classes = _normalize_class_set(det.get("classes"))
        if not exclude:
            exclude = _normalize_class_set(det.get("exclude"))

        raw_conf = det.get("confidence", det.get("confidence_floor"))
        if raw_conf is not None:
            result["confidence"] = float(raw_conf)

        raw_model = det.get("model")
        if raw_model is not None and str(raw_model).strip() != "":
            model_p = Path(os.path.expandvars(str(raw_model))).expanduser()
            model_p = (model_p if model_p.is_absolute() else (cfg_path.parent / model_p)).resolve()
            result["model_path"] = str(model_p)

    result["classes"] = classes
    result["exclude"] = exclude
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bipod-image",
        description="Unified batch image sorter for RTX (RF-DETR), OpenVINO (YOLO), and RKNN (YOLO).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help=f"path to YAML config (default: auto-detect {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--backend",
        "-b",
        choices=["auto", "rtx", "ov", "rknn"],
        default=DEFAULT_BACKEND,
        help="inference backend: auto (default), rtx, ov, or rknn",
    )
    parser.add_argument(
        "--input",
        "-i",
        default=DEFAULT_SOURCE,
        help=f"source directory to scan (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=DEFAULT_OUTPUT,
        help=f"destination root for sorted folders (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        help="path to model file or OpenVINO model directory (overrides detection.model in config)",
    )
    parser.add_argument(
        "--multi-mode",
        choices=["combine", "copy_each", "single"],
        default=DEFAULT_MULTI_MODE,
        help=f"multi-class folder mode: combine (default: {DEFAULT_MULTI_MODE}), copy_each, or single",
    )
    parser.add_argument(
        "--conf",
        "-c",
        type=float,
        default=None,
        help=f"detection confidence threshold between 0.0 and 1.0 (default: config or {DEFAULT_CONF})",
    )
    parser.add_argument(
        "--mode",
        choices=["resize", "tile", "auto", "both", "hybrid"],
        default=DEFAULT_MODE,
        help=f"detection tiling/resize mode (default: {DEFAULT_MODE})",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=None,
        help=f"tile width/height in pixels (default: config or {DEFAULT_TILE_SIZE})",
    )
    parser.add_argument(
        "--tile-overlap",
        type=int,
        default=None,
        help=f"overlap between adjacent tiles in pixels (default: config or {DEFAULT_TILE_OVERLAP})",
    )
    parser.add_argument(
        "--tile-threshold",
        type=int,
        default=None,
        help=f"long-edge pixel threshold for tiling (default: config or {DEFAULT_TILE_THRESHOLD})",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help=f"device selector for OpenVINO backend (default: {DEFAULT_DEVICE})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="preview routing decisions without writing sorted files, failures.csv, or summary",
    )
    return parser.parse_args()


# --- BACKEND AUTODETECTION & FACTORY ---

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


def resolve_backend(requested: str, model_path: str) -> str:
    if requested != "auto":
        return requested

    ext = Path(model_path).suffix.lower()
    if ext == ".rknn":
        return "rknn"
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
        "Specify --backend {rtx,ov,rknn} explicitly."
    )


def build_backend(backend_name: str, args: argparse.Namespace, model_path: str, tile_size: int):
    if backend_name == "rtx":
        from backends.rtx_rfdetr import RtxRfdetrBackend
        return RtxRfdetrBackend(model_path=model_path)
    if backend_name == "ov":
        from backends.ov_yolo import OvYoloBackend
        return OvYoloBackend(model_path=model_path, device=args.device)
    if backend_name == "rknn":
        from backends.rknn_yolo import RknnYoloBackend
        return RknnYoloBackend(model_path=model_path, input_size=tile_size)
    raise ValueError(f"Unsupported backend: {backend_name}")


# --- CLASSIFICATION, FILTERING & FORENSIC HELPERS ---

def _build_priority_rank(priority_list: list[str] | None) -> dict[str, int]:
    ordered = priority_list if priority_list else PRIORITY
    return {str(name).strip().lower(): idx for idx, name in enumerate(ordered) if str(name).strip()}


def _sanitise_category(name: str) -> str:
    cleaned = _SAFE_CATEGORY_RE.sub("_", str(name).strip()).strip()
    return cleaned or "unclassified"


def filter_classes(
    detected: set[str],
    allowed: set[str],
    excluded: set[str],
) -> set[str]:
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


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_forensic_sort_stamp(
    dest_path: str,
    src_path: str,
    categories: list[str],
    tz_spec: str | None,
    forensics_cfg: dict,
    manifest_records: list[dict],
) -> None:
    if not forensics_cfg or not bool(forensics_cfg.get("enabled", False)):
        return
    if not bool(forensics_cfg.get("sort_enabled", False)):
        return

    digest = sha256_file(dest_path)
    stamp = _now_stamped(tz_spec).isoformat(timespec="seconds")
    origin = forensics_cfg.get("origin") if isinstance(forensics_cfg.get("origin"), dict) else {}

    if fmod is not None and bool(forensics_cfg.get("jpeg_metadata_enabled", False)):
        try:
            embed_fn = getattr(fmod, "embed_jpeg_metadata", None) or getattr(
                fmod, "embed_image_provenance", None
            )
            if callable(embed_fn):
                embed_fn(
                    dest_path,
                    {
                        "sorted_at": stamp,
                        "categories": ",".join(categories),
                        "sha256": digest,
                        "source_path": src_path,
                        "origin": origin,
                    },
                )
        except Exception as exc:
            print(f"\n[forensics-warn] {dest_path}: {exc}", file=sys.stderr)

    if bool(forensics_cfg.get("write_sidecar", True)):
        manifest_records.append({
            "timestamp": stamp,
            "dest_path": dest_path,
            "source_path": src_path,
            "categories": categories,
            "sha256": digest,
            "origin": origin,
        })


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


# --- FAILURE LOGGING (`failures.csv`) ---

def log_failure(log_path: str, stage: str, img_path: str, reason: str, tz_spec: str | None = None) -> None:
    p = Path(log_path)
    is_new = not p.exists() or p.stat().st_size == 0
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        if is_new:
            writer.writerow(["timestamp", "stage", "path", "reason"])
        writer.writerow([
            _now_stamped(tz_spec).isoformat(timespec="seconds"),
            stage,
            str(img_path),
            reason,
        ])


def safe_log_failure(log_path: str, stage: str, img_path: str, reason: str, tz_spec: str | None = None) -> None:
    try:
        log_failure(log_path, stage, img_path, reason, tz_spec=tz_spec)
    except Exception as exc:
        print(f"[log-error] Could not log {img_path}: {exc}", file=sys.stderr)


# --- IMAGE VALIDATION & RESILIENCE ---

def load_and_validate_image(
    path: str,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[object | None, str, str]:
    p = Path(path)
    try:
        if not p.is_file():
            return None, "not a regular file", "junk"

        size = p.stat().st_size
        if size == 0:
            return None, "empty file (0 bytes)", "junk"
        if size > max_bytes:
            return None, f"file too large ({size / 1e6:.1f} MB > {max_bytes / 1e6:.1f} MB)", "junk"

        with Image.open(p) as im:
            w, h = im.size
            if w <= 0 or h <= 0:
                return None, f"invalid header dimensions ({w}x{h})", "junk"
            if w * h > max_pixels:
                return None, f"decompression bomb ({w}x{h} = {w * h} px > {max_pixels})", "bomb"

        img = cv2.imread(str(p))
        if img is None or not hasattr(img, "size") or img.size == 0:
            return None, "cv2.imread returned empty or corrupt image", "junk"

        h, w = img.shape[:2]
        if w <= 0 or h <= 0:
            return None, f"invalid decoded dimensions ({w}x{h})", "junk"
        if w * h > max_pixels:
            return None, f"decompression bomb on decoded raster ({w}x{h})", "bomb"

        return img, "ok", "ok"

    except Image.DecompressionBombError as exc:
        return None, f"decompression bomb: {exc}", "bomb"
    except UnidentifiedImageError:
        return None, "unrecognised or fuzzed image format", "junk"
    except (OSError, ValueError, SyntaxError, OverflowError, cv2.error) as exc:
        msg = str(exc)
        if "bomb" in msg.lower() or "exceeds" in msg.lower():
            return None, f"decompression bomb: {msg}", "bomb"
        return None, f"unreadable or corrupt image: {msg}", "junk"


def clamp_long_edge(img, max_edge: int):
    h, w = img.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return img, long_edge

    scale = max_edge / long_edge
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    resized = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
    return resized, max(resized.shape[:2])


# --- INFERENCE & DETECTION EXTRACTION ---

def extract_class_names(detections: sv.Detections, conf_thresh: float) -> set[str]:
    if detections is None or len(detections) == 0:
        return set()

    filtered = (
        detections[detections.confidence >= conf_thresh]
        if getattr(detections, "confidence", None) is not None
        else detections
    )
    if len(filtered) == 0:
        return set()

    data = getattr(filtered, "data", None) or {}
    if "class_name" in data and data["class_name"] is not None:
        return {str(name) for name in data["class_name"]}

    if getattr(filtered, "class_id", None) is not None:
        return {str(int(cid)) for cid in filtered.class_id}

    return set()


def run_detection_pipeline(
    img,
    detector,
    slicer: sv.InferenceSlicer,
    conf_thresh: float,
    mode: str,
    tile_threshold: int,
) -> set[str]:
    prepared_img, long_edge = clamp_long_edge(img, DEFAULT_MAX_EDGE)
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

    first_dets = detector.predict_bgr(prepared_img, conf_thresh)
    found = extract_class_names(first_dets, conf_thresh)
    if not found and can_tile:
        tiled_dets = slicer(prepared_img)
        found.update(extract_class_names(tiled_dets, conf_thresh))
    return found


# --- MAIN ---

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
    tile_overlap = args.tile_overlap if args.tile_overlap is not None else (
        cfg_data["tile_overlap"] if cfg_data["tile_overlap"] is not None else DEFAULT_TILE_OVERLAP
    )
    tile_threshold = args.tile_threshold if args.tile_threshold is not None else (
        cfg_data["tile_threshold"] if cfg_data["tile_threshold"] is not None else DEFAULT_TILE_THRESHOLD
    )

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

    try:
        backend_name = resolve_backend(args.backend, model_path)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"--> Backend '{backend_name}' | model [{model_source}]: {model_path} "
        f"| tile_size={tile_size} | conf={conf_thresh:.2f} | multi_mode={multi_mode}"
    )

    detector = None
    try:
        detector = build_backend(backend_name, args, model_path, tile_size=tile_size)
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
            dirs[:] = [d for d in dirs if not is_within(os.path.join(root, d), output_root)]
            for filename in files:
                if Path(filename).suffix.lower() in IMAGE_EXTENSIONS:
                    all_image_paths.append(os.path.join(root, filename))

        all_image_paths.sort()
        total_scanned = len(all_image_paths)
        print(f"--> Found {total_scanned} images to analyze and sort.")
        if total_scanned == 0:
            return 0

        log_path = os.path.join(output_root, "failures.csv")
        summary_path = os.path.join(output_root, "run_summary.txt")
        manifest_path = os.path.join(output_root, "sorted_forensics.json")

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

        pbar = tqdm(all_image_paths, desc=f"Sorting ({backend_name})", unit="img")
        for img_path in pbar:
            img, why, category = load_and_validate_image(img_path)
            if img is None:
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

            try:
                raw_classes = run_detection_pipeline(
                    img=img,
                    detector=detector,
                    slicer=slicer,
                    conf_thresh=conf_thresh,
                    mode=args.mode,
                    tile_threshold=tile_threshold,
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
                dest_path = resolve_unique_destination(
                    make_destination(img_path, source_dir, target_folder)
                )
                if args.dry_run:
                    print(f"\n[dry-run] {img_path} -> {dest_path}")
                    class_counts[cat_name] += 1
                    any_copied = True
                else:
                    try:
                        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                        shutil.copy2(img_path, dest_path)
                        apply_forensic_sort_stamp(
                            dest_path=dest_path,
                            src_path=img_path,
                            categories=categories,
                            tz_spec=tz_spec,
                            forensics_cfg=forensics_cfg,
                            manifest_records=manifest_records,
                        )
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
            decompression_bomb_count
            + junk_image_count
            + inference_fail_count
            + copy_fail_count
        )

        print("\n-- Class summary --")
        for name, count in class_counts.most_common():
            print(f"  {name:20s} {count}")

        print("\n-- Resilience & skip summary --")
        print(f"  decompression_bombs  {decompression_bomb_count}")
        print(f"  junk_or_bad_images   {junk_image_count}")
        print(f"  inference_failures   {inference_fail_count}")
        print(f"  copy_failures        {copy_fail_count}")

        run_stamp = _now_stamped(tz_spec).isoformat()
        if args.dry_run:
            print("\nDry run complete. No files were written.")
        else:
            if manifest_records:
                with open(manifest_path, "w", encoding="utf-8") as mf:
                    json.dump(
                        {"generated_at": run_stamp, "entries": manifest_records},
                        mf,
                        indent=2,
                    )
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write(f"Batch Run Summary: {run_stamp}\n")
                f.write(f"Backend: {backend_name} (requested: {args.backend})\n")
                f.write(f"Device: {args.device if backend_name == 'ov' else 'default'}\n")
                f.write(f"Model: {model_path} (source: {model_source})\n")
                f.write(f"Tile Size: {tile_size}\n")
                f.write(f"Confidence Threshold: {conf_thresh}\n")
                f.write(f"Multi-Category Mode: {multi_mode}\n")
                f.write(f"Input Directory: {source_dir}\n")
                f.write(f"Output Directory: {output_root}\n")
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
            detector.close()


if __name__ == "__main__":
    sys.exit(main())
