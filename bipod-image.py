#!/usr/bin/env python3
"""
Unified Bipod Image Batch Sorter (`bipod_image.py`)

Batch-sorts images into folders based on object detections across:
  - rtx  : NVIDIA TensorRT + RF-DETR
  - ov   : OpenVINO + YOLO (CPU / GPU / NPU / AUTO)
  - rknn : Rockchip RKNN NPU + YOLO models

Design & resilience notes:
- Supports `--backend auto` (default), which inspects model extensions/paths
  first (`.rknn`, OpenVINO XML/directory, `.trt`/`.engine`) and falls back to
  installed runtimes—preferring `rtx` (`rfdetr`) over `ov` (`ultralytics`) when
  both are available.
- Reads `detection.model` and optional class priority / multi-category settings
  from `bipod-config.yaml` (or `--config`) by default, allowing CLI flags to
  override them.
- Keeps backend imports lazy inside `build_backend()` so machines only need the
  runtime SDKs they actually run.
- Validates file size, image header dimensions, decompression bombs, and
  decoded OpenCV rasters before inference, tracking counters and appending
  structured entries to `failures.csv` without aborting the batch.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import sys
import time

import cv2
from PIL import Image, UnidentifiedImageError
import supervision as sv
from tqdm import tqdm

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

# --- DEFAULT CONFIGURATION ---
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = "bipod-config.yaml"
DEFAULT_BACKEND = "auto"
DEFAULT_SOURCE = "~/Pictures"
DEFAULT_OUTPUT = "~/Pictures_Sorted"
DEFAULT_CONF = 0.40
DEFAULT_MODE = "auto"
DEFAULT_MULTI_MODE = "combine"  # combine ("a+b"), copy_each, or single
DEFAULT_TILE_THRESHOLD = 1000
DEFAULT_TILE_SIZE = 640
DEFAULT_TILE_OVERLAP = 100
DEFAULT_MAX_EDGE = 3840
DEFAULT_DEVICE = "AUTO"

# Defensive limits against oversized/corrupt/fuzzed inputs and pixel bombs.
DEFAULT_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_PIXELS = 100_000_000

# Fallback priority order when multiple classes are detected in a single image.
PRIORITY: list[str] = [
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
    "train",
    "boat",
    # Livestock and animals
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

# Set Pillow's global decompression bomb threshold slightly above DEFAULT_MAX_PIXELS
# so our validation logic can classify and log oversized headers cleanly.
Image.MAX_IMAGE_PIXELS = DEFAULT_MAX_PIXELS * 2


# --- CONFIG & CLI ---

def _find_default_config() -> Path | None:
    """Locate bipod-config.yaml if present in CWD or SCRIPT_DIR."""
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


def _extract_priority_list(data: dict) -> list[str] | None:
    """Extract ordered class priority list from YAML config if present."""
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
    """Extract multi-category output mode from YAML config if present."""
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


def load_config_settings(config_arg: str | None) -> dict:
    """
    Read `detection.model`, optional class `priority`, and optional `multi_category`
    settings from YAML config.
    """
    result = {
        "model_path": None,
        "config_path": None,
        "priority": None,
        "multi_mode": None,
    }
    explicit = config_arg is not None and str(config_arg).strip() != ""
    if explicit:
        cfg_path = Path(os.path.expandvars(str(config_arg))).expanduser()
        if not cfg_path.is_absolute():
            cfg_path = (Path.cwd() / cfg_path).resolve()
        else:
            cfg_path = cfg_path.resolve()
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

    det = data.get("detection")
    if isinstance(det, dict):
        raw_model = det.get("model")
        if raw_model is not None and str(raw_model).strip() != "":
            model_p = Path(os.path.expandvars(str(raw_model))).expanduser()
            if not model_p.is_absolute():
                model_p = (cfg_path.parent / model_p).resolve()
            else:
                model_p = model_p.resolve()
            result["model_path"] = str(model_p)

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
        help=(
            "inference backend: auto (default), rtx (TensorRT/RF-DETR), "
            "ov (OpenVINO/YOLO), or rknn (Rockchip NPU/YOLO)"
        ),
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
        default=None,
        help=(
            "how multiple detected classes are output in priority order: "
            "combine ('a+b' folder), copy_each (copy to each class folder), "
            f"or single (top priority only; default: {DEFAULT_MULTI_MODE})"
        ),
    )
    parser.add_argument(
        "--conf",
        "-c",
        type=float,
        default=DEFAULT_CONF,
        help=f"detection confidence threshold between 0.0 and 1.0 (default: {DEFAULT_CONF})",
    )
    parser.add_argument(
        "--mode",
        choices=["resize", "tile", "auto", "both", "hybrid"],
        default=DEFAULT_MODE,
        help=(
            "resize: downscale & single pass; "
            "tile: always tile; "
            "auto: tile if long edge >= --tile-threshold; "
            "both/hybrid: single pass first, tile if nothing found and long edge >= --tile-threshold "
            f"(default: {DEFAULT_MODE})"
        ),
    )
    parser.add_argument(
        "--tile-threshold",
        type=int,
        default=DEFAULT_TILE_THRESHOLD,
        help=f"long-edge pixel threshold for tiling (default: {DEFAULT_TILE_THRESHOLD})",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=DEFAULT_TILE_SIZE,
        help=f"tile width/height in pixels (default: {DEFAULT_TILE_SIZE})",
    )
    parser.add_argument(
        "--tile-overlap",
        type=int,
        default=DEFAULT_TILE_OVERLAP,
        help=f"overlap between adjacent tiles in pixels (default: {DEFAULT_TILE_OVERLAP})",
    )
    parser.add_argument(
        "--max-edge",
        type=int,
        default=DEFAULT_MAX_EDGE,
        help=f"maximum long edge before processing (default: {DEFAULT_MAX_EDGE})",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help=f"device selector for OpenVINO backend, e.g. AUTO, CPU, GPU, GPU.1, NPU (default: {DEFAULT_DEVICE})",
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
    """Return True if a Python module can be imported without raising ImportError."""
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False


def _is_openvino_model(path: str) -> bool:
    """Detect OpenVINO IR directories (.xml/.bin) or standalone XML/ONNX model files."""
    p = Path(path)
    if p.is_dir():
        return any(p.glob("*.xml"))
    return p.suffix.lower() in {".xml", ".onnx"}


def resolve_backend(requested: str, model_path: str) -> str:
    """
    Resolve which backend ('rtx', 'ov', or 'rknn') to use.

    When `requested == "auto"`:
      1. Inspect model path / extension clues first.
      2. Fall back to installed runtimes, preferring `rtx` (`rfdetr`) over `ov`
         (`ultralytics`) when both are present.
    """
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


def build_backend(backend_name: str, args: argparse.Namespace, model_path: str):
    """Instantiate only the selected backend module lazily."""
    if backend_name == "rtx":
        from backends.rtx_rfdetr import RtxRfdetrBackend

        return RtxRfdetrBackend(model_path=model_path)

    if backend_name == "ov":
        from backends.ov_yolo import OvYoloBackend

        return OvYoloBackend(model_path=model_path, device=args.device)

    if backend_name == "rknn":
        from backends.rknn_yolo import RknnYoloBackend

        return RknnYoloBackend(model_path=model_path, input_size=args.tile_size)

    raise ValueError(f"Unsupported backend: {backend_name}")


# --- CLASSIFICATION & PATH HELPERS ---

def _build_priority_rank(priority_list: list[str] | None) -> dict[str, int]:
    """Build case-insensitive priority ranking map from config or default list."""
    ordered = priority_list if priority_list else PRIORITY
    return {str(name).strip().lower(): idx for idx, name in enumerate(ordered) if str(name).strip()}


def _sanitise_category(name: str) -> str:
    cleaned = _SAFE_CATEGORY_RE.sub("_", str(name).strip()).strip()
    return cleaned or "unclassified"


def rank_detected_classes(
    detected_classes: set[str],
    rank_map: dict[str, int] | None = None,
) -> list[str]:
    """Return detected classes sorted by priority rank (lowest index = highest priority)."""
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
    """
    Resolve one or more output category folder names in priority order:
    - `combine`: `["person+car"]` (or single class name when 1 class detected)
    - `copy_each`: `["person", "car"]` in priority order
    - `single`: `["person"]` (highest-priority class only)
    - empty: `["empty_or_unknown"]`
    """
    ordered = rank_detected_classes(detected_classes, rank_map=rank_map)
    if not ordered:
        return ["empty_or_unknown"]

    mode = (multi_mode or DEFAULT_MULTI_MODE).lower()
    if mode == "copy_each":
        return [_sanitise_category(c) for c in ordered]
    if mode == "single":
        return [_sanitise_category(ordered[0])]
    # Default: "combine"
    return ["+".join(_sanitise_category(c) for c in ordered)]


def is_within(path: str, parent: str) -> bool:
    """Return True if `path` is equal to or nested inside `parent`."""
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def make_destination(img_path: str, source_dir: str, target_folder: str) -> str:
    """
    Preserve relative subdirectory structure while prefixing parent directory names
    to avoid collisions when different folders contain identically named files.
    """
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
    """Append `_1`, `_2`, ... if `dest_path` already exists on disk."""
    if not os.path.exists(dest_path):
        return dest_path
    stem, ext = os.path.splitext(dest_path)
    counter = 1
    while os.path.exists(f"{stem}_{counter}{ext}"):
        counter += 1
    return f"{stem}_{counter}{ext}"


# --- FAILURE LOGGING (`failures.csv`) ---

def log_failure(log_path: str, stage: str, img_path: str, reason: str) -> None:
    """Append a structured failure entry (`timestamp,stage,path,reason`) to CSV."""
    p = Path(log_path)
    is_new = not p.exists() or p.stat().st_size == 0
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        if is_new:
            writer.writerow(["timestamp", "stage", "path", "reason"])
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            stage,
            str(img_path),
            reason,
        ])


def safe_log_failure(log_path: str, stage: str, img_path: str, reason: str) -> None:
    """Write to `failures.csv` without allowing logging errors to abort batch sorting."""
    try:
        log_failure(log_path, stage, img_path, reason)
    except Exception as exc:
        print(f"[log-error] Could not log {img_path}: {exc}", file=sys.stderr)


# --- IMAGE VALIDATION & RESILIENCE ---

def load_and_validate_image(
    path: str,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[object | None, str, str]:
    """
    Validate and decode an image safely against decompression bombs, fuzzed/corrupt
    headers, truncated/malformed streams, and oversized rasters.

    Returns:
        (img_bgr_or_None, status_reason, category)
        where `category` is one of: "ok", "bomb", "junk".
    """
    p = Path(path)
    try:
        if not p.is_file():
            return None, "not a regular file", "junk"

        size = p.stat().st_size
        if size == 0:
            return None, "empty file (0 bytes)", "junk"
        if size > max_bytes:
            return None, f"file too large ({size / 1e6:.1f} MB > {max_bytes / 1e6:.1f} MB)", "junk"

        # Inspect header dimensions via Pillow before allocating full raster buffers.
        with Image.open(p) as im:
            w, h = im.size
            if w <= 0 or h <= 0:
                return None, f"invalid header dimensions ({w}x{h})", "junk"
            if w * h > max_pixels:
                return None, f"decompression bomb ({w}x{h} = {w * h} px > {max_pixels})", "bomb"

        # Decode raster via OpenCV and re-verify decoded dimensions.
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
    """Downscale an image proportionally if its longest edge exceeds `max_edge`."""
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
    """Extract detected class names from normalized `sv.Detections`."""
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
    max_edge: int,
    tile_threshold: int,
) -> set[str]:
    """
    Execute detection according to `--mode` (`resize`, `tile`, `auto`, `both`, `hybrid`).
    """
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

    # "both" and "hybrid": try single-pass detection first; only tile if empty & large enough.
    first_dets = detector.predict_bgr(prepared_img, conf_thresh)
    found = extract_class_names(first_dets, conf_thresh)
    if not found and can_tile:
        tiled_dets = slicer(prepared_img)
        found.update(extract_class_names(tiled_dets, conf_thresh))
    return found


# --- MAIN ---

def main() -> int:
    args = parse_args()

    # Validate numeric CLI options early.
    if args.tile_size <= 0:
        print("Error: --tile-size must be positive.", file=sys.stderr)
        return 2
    if args.max_edge <= 0:
        print("Error: --max-edge must be positive.", file=sys.stderr)
        return 2
    if args.tile_threshold < 0:
        print("Error: --tile-threshold must be >= 0.", file=sys.stderr)
        return 2
    if not 0 <= args.tile_overlap < args.tile_size:
        print(
            "Error: --tile-overlap must be >= 0 and smaller than --tile-size.",
            file=sys.stderr,
        )
        return 2
    if not 0.0 <= args.conf <= 1.0:
        print("Error: --conf must be between 0.0 and 1.0.", file=sys.stderr)
        return 2

    try:
        cfg_data = load_config_settings(args.config)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    cfg_model_path = cfg_data["model_path"]
    cfg_used = cfg_data["config_path"]
    rank_map = _build_priority_rank(cfg_data["priority"])
    multi_mode = args.multi_mode or cfg_data["multi_mode"] or DEFAULT_MULTI_MODE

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
        f"--> Selected backend '{backend_name}' (requested: '{args.backend}') "
        f"with model [{model_source}]: {model_path} (multi_mode={multi_mode})"
    )

    try:
        detector = build_backend(backend_name, args, model_path)
    except Exception as exc:
        print(
            f"Error: could not initialize '{backend_name}' backend: {exc}",
            file=sys.stderr,
        )
        return 1

    slicer = sv.InferenceSlicer(
        callback=lambda tile_bgr: detector.predict_bgr(tile_bgr, args.conf),
        slice_wh=(args.tile_size, args.tile_size),
        overlap_wh=(args.tile_overlap, args.tile_overlap),
        overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION,
    )

    try:
        print(f"--> Scanning images in {source_dir}...")
        all_image_paths: list[str] = []
        for root, dirs, files in os.walk(source_dir):
            # Skip any output folder tree located inside source_dir.
            dirs[:] = [
                d
                for d in dirs
                if not is_within(os.path.join(root, d), output_root)
            ]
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

        if not args.dry_run:
            os.makedirs(output_root, exist_ok=True)
            os.makedirs(os.path.join(output_root, "empty_or_unknown"), exist_ok=True)

        class_counts: Counter[str] = Counter()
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
                    safe_log_failure(log_path, stage, img_path, why)
                continue

            try:
                detected_classes = run_detection_pipeline(
                    img=img,
                    detector=detector,
                    slicer=slicer,
                    conf_thresh=args.conf,
                    mode=args.mode,
                    max_edge=args.max_edge,
                    tile_threshold=args.tile_threshold,
                )
            except Exception as exc:
                inference_fail_count += 1
                print(f"\n[skip:inference] {img_path}: {exc}", file=sys.stderr)
                if not args.dry_run:
                    safe_log_failure(log_path, "inference", img_path, str(exc))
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
                        class_counts[cat_name] += 1
                        any_copied = True
                    except Exception as exc:
                        copy_fail_count += 1
                        print(f"\n[copy-fail] {img_path} -> {dest_path}: {exc}", file=sys.stderr)
                        safe_log_failure(log_path, "copy", img_path, str(exc))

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

        if args.dry_run:
            print("\nDry run complete. No files were written.")
        else:
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write(f"Batch Run Summary: {datetime.now().isoformat()}\n")
                f.write(f"Backend: {backend_name} (requested: {args.backend})\n")
                f.write(f"Device: {args.device if backend_name == 'ov' else 'default'}\n")
                f.write(f"Model: {model_path} (source: {model_source})\n")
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
        detector.close()


if __name__ == "__main__":
    sys.exit(main())
