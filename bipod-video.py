#!/usr/bin/env python3
"""
Bipod Video — Standalone (no bipod_forensic dependency)

Architecture:
  - Supervisor process owns CLI, job scheduling, pause/resume, CSV output.
  - One persistent inference process owns the selected detector/model.
  - One isolated worker process handles each video; tracker state never crosses videos.
  - Workers request inference over bounded multiprocessing queues.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import getpass
import hashlib
from io import BytesIO
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import queue
import re
import socket
import sys
import threading
import time
import traceback

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import supervision as sv
from tqdm import tqdm

from modules.backend import build_backend, resolve_backend  # noqa: F401
from modules.config import load_config  # noqa: F401
from modules.forensic import (  # noqa: F401
    ForensicConfig,
    VideoProvenance,
    _render_snapshot_watermark,
    build_snapshot_provenance,
    build_video_provenance,
    collect_processor_context,
    export_forensic_snapshot,
    make_event_id,
    safe_component,
    sha256_file as _sha256_file,
    write_jpeg_sidecar,
)
from modules.recorder import CLASS_PRIORITY as PRIORITY  # noqa: F401

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Configuration and limits
# ---------------------------------------------------------------------------

DEFAULT_BACKEND = "auto"
DEFAULT_SOURCE = "~/Videos"
DEFAULT_OUTPUT = "~/Video_Events"
DEFAULT_CONF = 0.40
DEFAULT_SAMPLE_SEC = 1.0
DEFAULT_MODE = "auto"
DEFAULT_TILE_THRESHOLD = 1000
DEFAULT_TILE_SIZE = 640
DEFAULT_TILE_OVERLAP = 100
DEFAULT_MAX_EDGE = 1920
DEFAULT_DEVICE = "AUTO"

MAX_TRACKS_PER_VIDEO = 300
MAX_SNAPSHOTS_PER_VIDEO = 300

MAX_VIDEO_FILE_BYTES = 20 * 1024**3
MAX_VIDEO_DURATION_SEC = 24 * 60 * 60
MAX_FRAME_DIMENSION = 16384
MAX_FRAME_PIXELS = 40_000_000
MAX_DECODED_FRAMES = 10_000_000

_PERF_PATCHED_V3 = True

INFERENCE_QUEUE_SIZE = 2
INFERENCE_TIMEOUT_SEC = 120
WORKER_TIMEOUT_SEC = 300
SUPERVISOR_POLL_SEC = 0.25

PRIORITY_RANK = {name: idx for idx, name in enumerate(PRIORITY)}
ALLOWED_CLASSES = set(PRIORITY)

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".mjpg",
}

EVENT_FIELDS = [
    "video_file", "video_primary_class", "class_name",
    "start_time_sec", "end_time_sec", "duration_sec",
    "peak_confidence", "track_id", "snapshot_file",
    "snapshot_timestamp_sec", "snapshot_confidence",
    "event_id", "source_creation_time", "source_creation_time_utc",
    "source_creation_source", "detection_timestamp", "processing_timestamp",
    "processing_timezone", "backend", "model", "precision",
    "model_input_size", "snapshot_dimensions", "snapshot_sha256",
    "source_video_sha256", "processor_hostname", "processor_username",
    "processor_system",
]
SUMMARY_FIELDS = [
    "video_file", "primary_class", "total_unique_objects",
    "class_counts", "snapshots_saved", "status",
    "source_creation_time", "source_creation_time_utc",
    "source_video_sha256", "processor_hostname",
    "processor_username", "processor_system",
]


# ---------------------------------------------------------------------------
# Built-in config & model metadata helpers
# ---------------------------------------------------------------------------


def load_bipod_config(config_arg: str | None) -> tuple[dict, ForensicConfig, Path | None]:
    candidates: list[Path] = []
    if config_arg and str(config_arg).strip():
        p = Path(os.path.expandvars(str(config_arg))).expanduser()
        candidates.append(p if p.is_absolute() else (Path.cwd() / p))
    else:
        for name in ("config.yaml", "bipod-config.yaml"):
            p1 = Path.cwd() / name
            p2 = Path(__file__).resolve().parent / name
            candidates.extend([p1, p2])

    cfg_path: Path | None = None
    for cand in candidates:
        if cand.is_file():
            cfg_path = cand.resolve()
            break

    if config_arg and str(config_arg).strip() and cfg_path is None:
        raise FileNotFoundError(f"Config file not found: {config_arg}")

    if cfg_path is None:
        return {}, ForensicConfig(), None

    raw = load_config(cfg_path)

    fblock = raw.get("forensics") if isinstance(raw.get("forensics"), dict) else {}
    sha_block = fblock.get("sha256") if isinstance(fblock.get("sha256"), dict) else {}
    origin_block = fblock.get("origin") if isinstance(fblock.get("origin"), dict) else {}

    fcfg = ForensicConfig(
        enabled=bool(fblock.get("enabled", True)),
        videos_enabled=bool(fblock.get("videos_enabled", True)),
        snapshots_enabled=bool(fblock.get("snapshots_enabled", True)),
        watermark_enabled=bool(fblock.get("watermark_enabled", False)),
        watermark_position=str(fblock.get("watermark_position", "bottom_left")),
        watermark_compact=fblock.get("watermark_compact", "auto"),
        watermark_transparency=float(fblock.get("watermark_transparency", 0.85)),
        jpeg_quality=int(fblock.get("jpeg_quality", 90)),
        jpeg_metadata_enabled=bool(fblock.get("jpeg_metadata_enabled", True)),
        processor_metadata_enabled=True,
        snapshot_hash_enabled=bool(
            fblock.get("sha256_snapshot_enabled", sha_block.get("snapshot_hash_enabled", True))
        ),
        source_video_hash_enabled=bool(
            sha_block.get("source_video_hash_enabled", False)
        ),
        write_sidecar=bool(fblock.get("write_sidecar", True)),
        origin={
            k: str(v).strip()
            for k, v in origin_block.items()
            if isinstance(v, str) and v.strip()
        },
    )
    return raw, fcfg, cfg_path


def extract_model_settings_from_config(raw_cfg: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    if not isinstance(raw_cfg, dict):
        return out
    det = raw_cfg.get("detection") if isinstance(raw_cfg.get("detection"), dict) else {}
    model_val = det.get("model", raw_cfg.get("model"))
    if isinstance(model_val, dict):
        for key in ("path", "file", "weights", "name"):
            if isinstance(model_val.get(key), str) and model_val[key].strip():
                out["model"] = model_val[key].strip()
                break
        if isinstance(model_val.get("backend"), str) and model_val["backend"].strip():
            out["backend"] = model_val["backend"].strip().lower()
        if isinstance(model_val.get("device"), str) and model_val["device"].strip():
            out["device"] = model_val["device"].strip()
    elif isinstance(model_val, str) and model_val.strip():
        out["model"] = model_val.strip()

    if "backend" not in out and isinstance(det.get("backend"), str) and det["backend"].strip():
        out["backend"] = det["backend"].strip().lower()
    if "device" not in out and isinstance(det.get("device"), str) and det["device"].strip():
        out["device"] = det["device"].strip()
    return out


def introspect_detector_metadata(detector, backend_name: str, model_path: str, tile_size: int) -> dict:
    ext = Path(model_path).suffix.lower()
    precision = "int8" if "int8" in Path(model_path).name.lower() else (
        "fp16" if "fp16" in Path(model_path).name.lower() else ext.lstrip(".") or "unknown"
    )
    return {
        "backend": backend_name,
        "model": os.path.basename(model_path),
        "precision": precision,
        "model_input_size": f"{tile_size}x{tile_size}",
        "detector_class": type(detector).__name__ if detector is not None else "",
    }


# ---------------------------------------------------------------------------
# CLI and basic helpers
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        prog="bipod-video",
        description="Bipod video event extractor for RTX, OpenVINO and RKNN.",
    )
    p.add_argument("--config", "-y", default=None,
                   help="Path to config.yaml (auto-loads ./config.yaml if present)")
    p.add_argument("--backend", "-b", choices=["auto", "rtx", "ov", "rknn", "vip"], default=DEFAULT_BACKEND)
    p.add_argument("--input", "-i", default=DEFAULT_SOURCE)
    p.add_argument("--output", "-o", default=DEFAULT_OUTPUT)
    p.add_argument("--model", "-m", default=None,
                   help="Model path (optional if specified in config.yaml)")
    p.add_argument("--conf", "-c", type=float, default=DEFAULT_CONF)
    p.add_argument("--sample-sec", type=float, default=DEFAULT_SAMPLE_SEC)
    p.add_argument("--mode", choices=["resize", "tile", "auto"], default=DEFAULT_MODE)
    p.add_argument("--tile-threshold", type=int, default=DEFAULT_TILE_THRESHOLD)
    p.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    p.add_argument("--tile-overlap", type=int, default=DEFAULT_TILE_OVERLAP)
    p.add_argument("--max-edge", type=int, default=DEFAULT_MAX_EDGE)
    p.add_argument("--device", default=None)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--worker-timeout", type=float, default=WORKER_TIMEOUT_SEC,
                   help="maximum seconds without a worker heartbeat")
    p.add_argument("--inference-timeout", type=float, default=INFERENCE_TIMEOUT_SEC)
    p.add_argument("--max-video-workers", type=int, default=1,
                   help="currently limited to 1 to guarantee ordered inference responses")
    p.add_argument("--max-file-gb", type=float, default=20.0)
    p.add_argument("--max-duration-hours", type=float, default=24.0)

    wm_group = p.add_mutually_exclusive_group()
    wm_group.add_argument("--watermark", dest="watermark", action="store_true",
                          help="Enable visible forensic watermark on exported snapshots")
    wm_group.add_argument("--no-watermark", dest="watermark", action="store_false",
                          help="Disable visible forensic watermark on exported snapshots")
    p.set_defaults(watermark=None)

    p.add_argument("--watermark-position",
                   choices=["bottom_left", "bottom_right", "top_left", "top_right"],
                   default=None, help="Preferred corner for visible watermark")
    p.add_argument("--watermark-compact", choices=["auto", "true", "false"],
                   default=None, help="Compact watermark layout mode")
    p.add_argument("--no-snapshot-hash", action="store_true",
                   help="Disable SHA-256 hashing of exported snapshots")
    p.add_argument("--hash-source-video", action="store_true",
                   help="Compute SHA-256 hash of each original source video")
    return p.parse_args()


def extract_priority_rank(raw_cfg: dict) -> tuple[dict[str, int], set[str]]:
    raw_list = None
    if isinstance(raw_cfg, dict):
        raw_list = raw_cfg.get("priority")
        if raw_list is None and isinstance(raw_cfg.get("detection"), dict):
            raw_list = raw_cfg["detection"].get("priority")
    if isinstance(raw_list, (list, tuple)):
        cleaned = [str(x).strip().lower() for x in raw_list if str(x).strip()]
        if cleaned:
            return {name: idx for idx, name in enumerate(cleaned)}, set(cleaned) | ALLOWED_CLASSES
    return PRIORITY_RANK, ALLOWED_CLASSES


def extract_date_folder(video_prov: VideoProvenance) -> str:
    ts = getattr(video_prov, "source_creation_time", "") or ""
    m = re.match(r"^(\d{4}-\d{2}-\d{2})", ts.strip())
    return m.group(1) if m else "unknown_date"


def resolve_runtime_config(args) -> tuple[ForensicConfig, str | None, Path | None, dict[str, int], set[str]]:
    raw_cfg, forensic_cfg, cfg_path = load_bipod_config(args.config)
    cfg_model = extract_model_settings_from_config(raw_cfg)
    priority_rank, allowed_classes = extract_priority_rank(raw_cfg)

    resolved_model = args.model or cfg_model.get("model")
    if args.backend is None or args.backend == DEFAULT_BACKEND:
        args.backend = cfg_model.get("backend", DEFAULT_BACKEND)
    if args.device is None:
        args.device = cfg_model.get("device", DEFAULT_DEVICE)
    # Propagate detection.vip into args so build_backend (called in the
    # spawned inference process) can read it via getattr(args, "vip_cfg").
    det = raw_cfg.get("detection") if isinstance(raw_cfg.get("detection"), dict) else {}
    vip_cfg = det.get("vip") if isinstance(det.get("vip"), dict) else {}
    setattr(args, "vip_cfg", vip_cfg)

    if args.watermark is not None:
        forensic_cfg.watermark_enabled = bool(args.watermark)
    if args.watermark_position is not None:
        forensic_cfg.watermark_position = args.watermark_position
    if args.watermark_compact is not None:
        forensic_cfg.watermark_compact = (
            "auto" if args.watermark_compact == "auto"
            else (args.watermark_compact == "true")
        )
    if args.no_snapshot_hash:
        forensic_cfg.snapshot_hash_enabled = False
    if args.hash_source_video:
        forensic_cfg.source_video_hash_enabled = True

    forensic_cfg.jpeg_metadata_enabled = True
    forensic_cfg.processor_metadata_enabled = True
    return forensic_cfg, resolved_model, cfg_path, priority_rank, allowed_classes


def is_within(path: str | Path, parent: str | Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def pick_primary(names: set[str], priority_rank: dict[str, int] = PRIORITY_RANK) -> str:
    if not names:
        return "empty_or_unknown"
    ordered = sorted(names, key=lambda n: (priority_rank.get(n, len(priority_rank)), n))
    return "+".join(ordered)


def unique_video_prefix(video_rel: str) -> str:
    rel = Path(video_rel)
    readable = "_".join(rel.with_suffix("").parts)
    readable = safe_component(readable, 100)
    digest = hashlib.sha1(str(rel).encode("utf-8")).hexdigest()[:10]
    return f"{readable}_{digest}"


def validate_args(args):
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf must be between 0 and 1")
    if args.sample_sec <= 0:
        raise ValueError("--sample-sec must be greater than zero")
    if min(args.max_edge, args.tile_size, args.tile_threshold) <= 0:
        raise ValueError("--max-edge, --tile-size and --tile-threshold must be positive")
    if not 0 <= args.tile_overlap < args.tile_size:
        raise ValueError("--tile-overlap must be non-negative and smaller than --tile-size")
    if args.worker_timeout <= 0 or args.inference_timeout <= 0:
        raise ValueError("Timeouts must be positive")
    if args.max_video_workers != 1:
        raise ValueError("This release supports --max-video-workers 1; ordered RPC routing is intentional")
    if args.max_file_gb <= 0 or args.max_duration_hours <= 0:
        raise ValueError("Input file and duration limits must be positive")


# ---------------------------------------------------------------------------
# CSV management — supervisor process only
# ---------------------------------------------------------------------------

def open_compatible_csv(output_dir: str, filename: str, fields: list[str]):
    path = os.path.join(output_dir, filename)
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, "r", newline="", encoding="utf-8") as f:
            old_header = next(csv.reader(f), [])
        if old_header != fields:
            stem, ext = os.path.splitext(filename)
            path = os.path.join(output_dir, f"{stem}_unified{ext}")
            if os.path.exists(path) and os.path.getsize(path):
                with open(path, "r", newline="", encoding="utf-8") as f:
                    alt_header = next(csv.reader(f), [])
                if alt_header != fields:
                    raise ValueError(f"{path} has an incompatible CSV header")
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    handle = open(path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
    if not exists:
        writer.writeheader()
        handle.flush()
    return handle, writer, path


def append_failure(path: str, video_rel: str, category: str, reason: str):
    fields = ["timestamp", "video_file", "category", "reason"]
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, "r", newline="", encoding="utf-8") as existing:
            old_header = next(csv.reader(existing), [])
        if old_header != fields:
            path = os.path.splitext(path)[0] + "_unified.csv"
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(fields)
        w.writerow([datetime.now().isoformat(timespec="seconds"), video_rel, category, reason])
        f.flush()


# ---------------------------------------------------------------------------
# Backend construction and persistent inference service
# ---------------------------------------------------------------------------

def inference_process(request_q, response_q, backend_name, model_path, args, ready_q):
    """Owns the hardware runtime for its entire lifetime; never shares detector objects."""
    detector = None
    try:
        detector = build_backend(backend_name, model_path, args)
        model_meta = introspect_detector_metadata(
            detector, backend_name, model_path, args.tile_size
        )
        ready_q.put(("ready", model_meta))
        while True:
            request = request_q.get()
            if request is None:
                break
            request_id, image_bgr, conf = request
            try:
                detections = detector.predict_bgr(image_bgr, conf)
                if detections is None or len(detections) == 0:
                    payload = (
                        np.empty((0, 4), np.float32),
                        np.empty((0,), np.float32),
                        np.empty((0,), np.int32),
                        np.empty((0,), dtype=object),
                    )
                else:
                    det_data = getattr(detections, "data", None) or {}
                    names = det_data.get("class_name")
                    if names is None:
                        names = np.asarray(
                            [str(int(c)) for c in detections.class_id], dtype=object
                        )
                    payload = (
                        np.asarray(detections.xyxy, dtype=np.float32),
                        np.asarray(detections.confidence, dtype=np.float32),
                        np.asarray(detections.class_id, dtype=np.int32),
                        np.asarray(names, dtype=object),
                    )
                response_q.put((request_id, True, payload))
            except Exception as exc:
                response_q.put((request_id, False, f"{type(exc).__name__}: {exc}"))
    except Exception:
        try:
            ready_q.put(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        if detector is not None:
            try:
                detector.close()
            except Exception:
                pass


class InferenceClient:
    """Synchronous request/response adapter used by the video worker."""

    def __init__(self, request_q, response_q, timeout):
        self.request_q = request_q
        self.response_q = response_q
        self.timeout = timeout
        self.counter = 0

    def predict(self, image_bgr, conf_thresh):
        self.counter += 1
        request_id = self.counter
        try:
            self.request_q.put((request_id, image_bgr, conf_thresh), timeout=self.timeout)
        except queue.Full as exc:
            raise TimeoutError("Inference request queue remained full") from exc

        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Inference request {request_id} timed out")
            try:
                response_id, ok, payload = self.response_q.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if response_id != request_id:
                raise RuntimeError(
                    f"Inference response mismatch: expected {request_id}, got {response_id}"
                )
            if not ok:
                raise RuntimeError(f"Inference backend error: {payload}")
            xyxy, confidence, class_id, names = payload
            if len(xyxy) == 0:
                return sv.Detections.empty()
            return sv.Detections(
                xyxy=xyxy,
                confidence=confidence,
                class_id=class_id,
                data={"class_name": names},
            )


# ---------------------------------------------------------------------------
# Tracking, slicing and frame validation
# ---------------------------------------------------------------------------

def create_tracker(sampled_fps: float, conf_thresh: float):
    try:
        from trackers import ByteTrackTracker
        return ByteTrackTracker(
            frame_rate=sampled_fps,
            track_activation_threshold=conf_thresh,
            minimum_consecutive_frames=1,
            minimum_iou_threshold=0.3,
            lost_track_buffer=max(30, int(round(sampled_fps * 10))),
        )
    except ImportError:
        return sv.ByteTrack(
            frame_rate=max(1, int(round(sampled_fps))),
            lost_track_buffer=max(30, int(round(sampled_fps * 10))),
            track_activation_threshold=conf_thresh,
            minimum_matching_threshold=0.5,
            minimum_consecutive_frames=1,
        )


def update_tracker(tracker, detections):
    if hasattr(tracker, "update_with_detections"):
        return tracker.update_with_detections(detections)
    return tracker.update(detections)


def resolve_detection_class(cls_idx, detections, idx):
    data = getattr(detections, "data", None) or {}
    names = data.get("class_name")
    if names is not None and idx < len(names):
        return str(names[idx])
    try:
        from rfdetr.assets.coco_classes import COCO_CLASSES
        mapped = COCO_CLASSES.get(int(cls_idx))
        if mapped is not None:
            return str(mapped)
    except Exception:
        pass
    return str(cls_idx)


def prepare_and_detect_frame(img_bgr, detector, slicer, args, target_wh=None):
    max_edge = args.max_edge
    tile_threshold = args.tile_threshold
    mode = args.mode
    conf = args.conf

    proc_img = img_bgr
    if target_wh is not None:
        if img_bgr.shape[1] != target_wh[0] or img_bgr.shape[0] != target_wh[1]:
            proc_img = cv2.resize(img_bgr, target_wh, interpolation=cv2.INTER_AREA)
        long_edge = max(target_wh)
    else:
        h, w = img_bgr.shape[:2]
        long_edge = max(h, w)
        if long_edge > max_edge:
            scale = max_edge / long_edge
            proc_img = cv2.resize(
                img_bgr,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            long_edge = max(proc_img.shape[:2])

    use_tiles = mode == "tile" or (mode == "auto" and long_edge >= tile_threshold)
    detections = slicer(proc_img) if use_tiles else detector.predict(proc_img, conf)
    return detections, proc_img


def validate_frame(image):
    MAXD, MAXP = MAX_FRAME_DIMENSION, MAX_FRAME_PIXELS
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Decoder returned an empty frame")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"Unexpected decoded frame shape/dtype: {image.shape}/{image.dtype}")
    h, w = image.shape[:2]
    if h <= 0 or w <= 0 or h > MAXD or w > MAXD:
        raise ValueError(f"Frame dimensions exceed safety limits: {w}x{h}")
    if h * w > MAXP:
        raise ValueError(f"Frame pixel count exceeds safety limit: {w}x{h}")


def validate_video_file(video_path, args):
    p = Path(video_path)
    if p.is_symlink():
        raise ValueError("Symbolic-link video inputs are not accepted")
    if not p.is_file():
        raise ValueError("Input is not a regular file")
    if p.stat().st_size <= 0:
        raise ValueError("Video file is empty")
    if p.stat().st_size > args.max_file_gb * 1024**3:
        raise ValueError(f"Video exceeds file-size limit ({args.max_file_gb:g} GB)")


# ---------------------------------------------------------------------------
# Per-video worker
# ---------------------------------------------------------------------------

def _worker_log(msg: str):
    print(msg, file=sys.stderr, flush=True)


def video_worker(
    video_path, video_rel, args, snapshot_dir,
    forensic_cfg: ForensicConfig, processor_ctx: dict[str, str],
    priority_rank: dict[str, int],
    request_q, response_q, resume_event, stop_event, result_q, heartbeat_q,
):
    """Owns all decoding and tracking state for one video."""
    try:
        validate_video_file(video_path, args)
        client = InferenceClient(request_q, response_q, args.inference_timeout)
        # Perf #4: named callback avoids attribute lookup per tile
        _conf_for_tiles = args.conf
        def _tile_predict(tile, _client=client, _conf=_conf_for_tiles):
            return _client.predict(tile, _conf)
        slicer = sv.InferenceSlicer(
            callback=_tile_predict,
            slice_wh=(args.tile_size, args.tile_size),
            overlap_wh=(args.tile_overlap, args.tile_overlap),
            overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION,
        )

        events = []
        tracks = {}
        snapshots_saved = 0
        snapshot_limit_warned = False
        prefix = unique_video_prefix(video_rel)
        decoded_frames = 0

        with av.open(video_path) as container:
            if not container.streams.video:
                raise ValueError("No video stream found")
            stream = container.streams.video[0]
            if stream.average_rate is None:
                raise ValueError("Could not determine average frame rate")
            native_fps = float(stream.average_rate)
            if not np.isfinite(native_fps) or native_fps <= 0:
                raise ValueError(f"Invalid video frame rate: {native_fps}")

            # Perf #1: enable frame-level decode threading (default is slice-only)
            try:
                cc = stream.codec_context
                if cc is not None:
                    cc.thread_type = "AUTO"
                    cc.thread_count = max(1, min(4, os.cpu_count() or 1))
            except Exception:
                pass

            # Perf #2: skip non-reference frames when aggressively subsampling
            frames_to_skip = max(1, round(native_fps * args.sample_sec))
            if frames_to_skip > 1 and args.sample_sec >= 1.0:
                try:
                    stream.codec_context.skip_frame = "NONREF"
                except Exception:
                    pass

            # Perf #3: precompute target resize dimensions from stream metadata
            target_wh = None
            try:
                cc = stream.codec_context
                if cc is not None and cc.width and cc.height:
                    w0, h0 = int(cc.width), int(cc.height)
                    long0 = max(w0, h0)
                    if long0 > args.max_edge:
                        scale = args.max_edge / long0
                        target_wh = (max(1, int(w0 * scale)), max(1, int(h0 * scale)))
            except Exception:
                target_wh = None

            duration = None
            if stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                duration = float(container.duration / av.time_base)
            if duration is not None and duration > args.max_duration_hours * 3600:
                raise ValueError(
                    f"Video duration exceeds limit ({args.max_duration_hours:g} hours)"
                )

            video_prov = build_video_provenance(
                container=container,
                stream=stream,
                video_path=video_path,
                video_rel=video_rel,
                duration_sec=duration,
                hash_source_video=forensic_cfg.source_video_hash_enabled,
            )

            sampled_fps = native_fps / frames_to_skip
            tracker = create_tracker(sampled_fps, args.conf)
            frame_idx = 0

            for frame in container.decode(video=0):
                decoded_frames += 1
                if decoded_frames > MAX_DECODED_FRAMES:
                    raise ValueError("Decoded frame count exceeds safety limit")

                resume_event.wait()
                if stop_event.is_set():
                    break

                if frame_idx % frames_to_skip != 0:
                    frame_idx += 1
                    if decoded_frames % 100 == 0:
                        heartbeat_q.put(time.monotonic())
                    continue

                # Perf #5: skip degenerate frames before the full to_ndarray cost
                if frame.width <= 0 or frame.height <= 0:
                    frame_idx += 1
                    continue
                image = frame.to_ndarray(format="bgr24")
                validate_frame(image)
                timestamp = (
                    float(frame.time) if frame.time is not None
                    else frame_idx / native_fps
                )
                detections, proc_img = prepare_and_detect_frame(
                    image, client, slicer, args, target_wh=target_wh
                )

                if args.debug:
                    print(
                        f"[VIDEO WORKER] {video_rel} @ {timestamp:.2f}s "
                        f"raw detections={len(detections)}",
                        flush=True,
                    )

                tracked = update_tracker(tracker, detections)
                if (
                    tracked is not None and len(tracked) > 0
                    and tracked.tracker_id is not None
                    and tracked.class_id is not None
                    and tracked.confidence is not None
                ):
                    for det_i, (xyxy, conf, cls_id, track_id) in enumerate(zip(
                        tracked.xyxy, tracked.confidence,
                        tracked.class_id, tracked.tracker_id,
                    )):
                        if track_id is None:
                            continue
                        tid = int(track_id)
                        class_name = resolve_detection_class(int(cls_id), tracked, det_i)
                        if class_name not in ALLOWED_CLASSES:
                            continue
                        confidence = float(conf)
                        if not np.isfinite(confidence):
                            continue

                        is_new = tid not in tracks
                        if is_new and len(tracks) >= MAX_TRACKS_PER_VIDEO:
                            continue

                        previous = tracks.get(tid)
                        if previous is not None:
                            previous["last_seen"] = timestamp
                            if confidence <= previous["peak_confidence"]:
                                continue

                        x1, y1, x2, y2 = map(int, xyxy)
                        pad_x = max(0, int((x2 - x1) * 0.10))
                        pad_y = max(0, int((y2 - y1) * 0.10))
                        cx1 = max(0, x1 - pad_x)
                        cy1 = max(0, y1 - pad_y)
                        cx2 = min(proc_img.shape[1], x2 + pad_x)
                        cy2 = min(proc_img.shape[0], y2 + pad_y)
                        if cx2 <= cx1 or cy2 <= cy1:
                            continue
                        crop = proc_img[cy1:cy2, cx1:cx2]
                        if crop.size == 0:
                            continue

                        subj_in_crop = (
                            max(0, x1 - cx1),
                            max(0, y1 - cy1),
                            min(crop.shape[1], x2 - cx1),
                            min(crop.shape[0], y2 - cy1),
                        )

                        event_id = (
                            previous["event_id"]
                            if previous and previous.get("event_id")
                            else make_event_id(prefix, tid, class_name)
                        )
                        tracks[tid] = {
                            "event_id": event_id,
                            "class_name": class_name,
                            "start_time": previous["start_time"] if previous else timestamp,
                            "last_seen": timestamp,
                            "peak_confidence": confidence,
                            "snapshot_file": "",
                            "snapshot_timestamp": timestamp,
                            "snapshot_confidence": confidence,
                            "provenance": None,
                            "best_crop": crop.copy(),
                            "best_subj_box": subj_in_crop,
                        }

                frame_idx += 1
                heartbeat_q.put(time.monotonic())

                if stop_event.is_set():
                    break

        class_counts = Counter(t["class_name"] for t in tracks.values())
        primary_class = pick_primary(set(class_counts), priority_rank)
        status = "interrupted" if stop_event.is_set() else "completed"

        primary_dir = safe_component(primary_class, 80)
        date_dir = extract_date_folder(video_prov)
        target_snap_dir = os.path.join(snapshot_dir, primary_dir, date_dir)
        if tracks:
            os.makedirs(target_snap_dir, exist_ok=True)

        for tid, track in tracks.items():
            crop = track.pop("best_crop", None)
            subj_in_crop = track.pop("best_subj_box", None)
            if crop is None:
                continue
            if snapshots_saved >= MAX_SNAPSHOTS_PER_VIDEO:
                if not snapshot_limit_warned:
                    print(
                        f"[WARNING] {video_rel}: snapshot limit "
                        f"({MAX_SNAPSHOTS_PER_VIDEO}) reached",
                        file=sys.stderr, flush=True,
                    )
                    snapshot_limit_warned = True
                continue

            snap_name = f"{prefix}_track{tid}_{safe_component(track['class_name'], 24)}.jpg"
            snap_rel_path = f"{primary_dir}/{date_dir}/{snap_name}"
            snap_prov = build_snapshot_provenance(
                event_id=track["event_id"],
                video_prov=video_prov,
                processor_ctx=processor_ctx,
                detection_class=track["class_name"],
                track_id=tid,
                confidence=track["peak_confidence"],
                detection_timestamp_sec=track["snapshot_timestamp"],
                snapshot_shape=crop.shape,
            )
            saved_ok, _snap_sha256, final_prov = export_forensic_snapshot(
                snapshot_dir=target_snap_dir,
                filename=snap_name,
                crop_bgr=crop,
                provenance=snap_prov,
                config=forensic_cfg,
                subject_box_in_crop=subj_in_crop,
                logger=_worker_log,
            )
            if saved_ok:
                track["snapshot_file"] = snap_rel_path
                track["provenance"] = final_prov
                snapshots_saved += 1
                if getattr(forensic_cfg, "write_sidecar", True):
                    write_jpeg_sidecar(
                        os.path.join(target_snap_dir, snap_name),
                        final_prov,
                        extra_fields={
                            "video_file": video_rel,
                            "video_primary_class": primary_class,
                            "track_id": tid,
                            "start_time_sec": round(track["start_time"], 2),
                            "end_time_sec": round(track["last_seen"], 2),
                            "duration_sec": round(max(0.0, track["last_seen"] - track["start_time"]), 2),
                            "snapshot_file": snap_rel_path,
                        },
                        logger=_worker_log,
                    )

        for tid, track in tracks.items():
            prov = track.get("provenance") or {}
            events.append({
                "video_file": video_rel,
                "video_primary_class": primary_class,
                "class_name": track["class_name"],
                "start_time_sec": round(track["start_time"], 2),
                "end_time_sec": round(track["last_seen"], 2),
                "duration_sec": round(max(0.0, track["last_seen"] - track["start_time"]), 2),
                "peak_confidence": round(max(0.0, track["peak_confidence"]), 4),
                "track_id": tid,
                "snapshot_file": track["snapshot_file"],
                "snapshot_timestamp_sec": (
                    round(track["snapshot_timestamp"], 2)
                    if track["snapshot_timestamp"] is not None else ""
                ),
                "snapshot_confidence": (
                    round(track["snapshot_confidence"], 4)
                    if track["snapshot_confidence"] is not None else ""
                ),
                "event_id": track.get("event_id", ""),
                "source_creation_time": prov.get("source_creation_time", video_prov.source_creation_time),
                "source_creation_time_utc": prov.get("source_creation_time_utc", video_prov.source_creation_time_utc),
                "source_creation_source": prov.get("source_creation_source", video_prov.source_creation_source),
                "detection_timestamp": prov.get("detection_timestamp", ""),
                "processing_timestamp": prov.get("processing_timestamp", ""),
                "processing_timezone": prov.get("processing_timezone", processor_ctx.get("processing_timezone", "")),
                "backend": prov.get("backend", processor_ctx.get("backend", "")),
                "model": prov.get("model", processor_ctx.get("model", "")),
                "precision": prov.get("precision", processor_ctx.get("precision", "")),
                "model_input_size": prov.get("model_input_size", processor_ctx.get("model_input_size", "")),
                "snapshot_dimensions": prov.get("snapshot_dimensions", ""),
                "snapshot_sha256": prov.get("snapshot_sha256", ""),
                "source_video_sha256": video_prov.source_video_sha256,
                "processor_hostname": processor_ctx.get("processor_hostname", ""),
                "processor_username": processor_ctx.get("processor_username", ""),
                "processor_system": processor_ctx.get("processor_system", ""),
            })

        summary = {
            "video_file": video_rel,
            "primary_class": primary_class,
            "total_unique_objects": len(tracks),
            "class_counts": dict(class_counts),
            "snapshots_saved": snapshots_saved,
            "status": status,
            "source_creation_time": video_prov.source_creation_time,
            "source_creation_time_utc": video_prov.source_creation_time_utc,
            "source_video_sha256": video_prov.source_video_sha256,
            "processor_hostname": processor_ctx.get("processor_hostname", ""),
            "processor_username": processor_ctx.get("processor_username", ""),
            "processor_system": processor_ctx.get("processor_system", ""),
        }
        result_q.put(("success", events, summary, ""))
    except Exception as exc:
        result_q.put(("error", [], {}, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))


# ---------------------------------------------------------------------------
# Supervisor and terminal controls
# ---------------------------------------------------------------------------

def terminal_reader(command_q):
    """Portable line-based controls: P/R/Q followed by Enter."""
    while True:
        try:
            command = input().strip().lower()
        except (EOFError, OSError):
            return
        if command in {"p", "pause", "r", "resume", "q", "quit", "stop"}:
            command_q.put(command)
            if command in {"q", "quit", "stop"}:
                return
        elif command:
            print("[CONTROL] Use P + Enter, R + Enter, or Q + Enter", flush=True)


def scan_videos(source_dir, output_root):
    videos = []
    for root, dirs, files in os.walk(source_dir, followlinks=False):
        dirs[:] = [
            d for d in dirs
            if not os.path.islink(os.path.join(root, d))
            and not is_within(os.path.join(root, d), output_root)
        ]
        for name in files:
            path = os.path.join(root, name)
            lower_name = name.lower()
            if (
                Path(lower_name).suffix in VIDEO_EXTENSIONS
                and not lower_name.endswith(".partial.mp4")
                and not os.path.islink(path)
            ):
                videos.append(path)
    return sorted(videos)


def main():
    args = parse_args()
    try:
        forensic_cfg, raw_model, cfg_path, priority_rank, allowed_classes = resolve_runtime_config(args)
        validate_args(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if not raw_model:
        print(
            "Error: no model specified. Pass --model/-m or set 'model:' in config.yaml.",
            file=sys.stderr,
        )
        return 2

    source_dir = os.path.abspath(os.path.expandvars(os.path.expanduser(args.input)))
    output_root = os.path.abspath(os.path.expandvars(os.path.expanduser(args.output)))
    model_path = os.path.abspath(os.path.expandvars(os.path.expanduser(raw_model)))

    if is_within(output_root, source_dir):
        print("Error: output directory cannot be inside the input directory", file=sys.stderr)
        return 2
    if not os.path.isdir(source_dir):
        print(f"Error: input directory does not exist: {source_dir}", file=sys.stderr)
        return 2
    if not os.path.exists(model_path):
        print(f"Error: model path not found: {model_path}", file=sys.stderr)
        return 1

    try:
        backend_name = resolve_backend(args.backend, model_path)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    os.makedirs(output_root, exist_ok=True)
    snapshot_dir = os.path.join(output_root, "snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)
    failure_path = os.path.join(output_root, "failures.csv")

    print(
        f"[SUPERVISOR] Backend={backend_name} model={model_path}"
        + (f" (config={cfg_path})" if cfg_path else "")
        + f"\n[SUPERVISOR] Mode={args.mode}, sample={args.sample_sec}s, "
        f"confidence={args.conf:.2f}, video workers=1\n"
        f"[FORENSIC] watermark={forensic_cfg.watermark_enabled} ({forensic_cfg.watermark_position}), "
        f"jpeg_meta=always_on, "
        f"snap_sha256={forensic_cfg.snapshot_hash_enabled}, "
        f"video_sha256={forensic_cfg.source_video_hash_enabled}",
        flush=True,
    )
    print(
        "[CONTROL] P + Enter = pause | R + Enter = resume | Q + Enter = stop",
        flush=True,
    )

    videos = scan_videos(source_dir, output_root)
    print(f"[SUPERVISOR] Found {len(videos)} video(s) in {source_dir}", flush=True)
    if not videos:
        return 0

    event_file = summary_file = None
    worker = inference = None
    request_q = response_q = ready_q = None
    result_q = heartbeat_q = None
    resume_event = stop_event = None
    command_q = queue.Queue()
    paused = False
    pause_started = None
    total_paused = 0.0
    cumulative = Counter()
    completed = 0
    failures = 0
    exit_code = 0

    ctx = mp.get_context("spawn")

    try:
        event_file, event_writer, event_csv = open_compatible_csv(
            output_root, "events.csv", EVENT_FIELDS
        )
        summary_file, summary_writer, summary_csv = open_compatible_csv(
            output_root, "video_summary.csv", SUMMARY_FIELDS
        )

        request_q = ctx.Queue(maxsize=INFERENCE_QUEUE_SIZE)
        response_q = ctx.Queue(maxsize=INFERENCE_QUEUE_SIZE)
        ready_q = ctx.Queue(maxsize=1)
        result_q = ctx.Queue(maxsize=1)
        heartbeat_q = ctx.Queue(maxsize=8)
        resume_event = ctx.Event()
        resume_event.set()
        stop_event = ctx.Event()

        inference = ctx.Process(
            target=inference_process,
            args=(request_q, response_q, backend_name, model_path, args, ready_q),
            name="BipodInference",
        )
        inference.start()

        try:
            state, detail = ready_q.get(timeout=180)
        except queue.Empty:
            raise RuntimeError("Inference process did not initialise within 180 seconds")
        if state != "ready":
            raise RuntimeError(f"Inference initialisation failed:\n{detail}")

        model_meta = detail if isinstance(detail, dict) else {}
        processor_ctx = collect_processor_context(
            backend_name=backend_name,
            model_path=model_path,
            device=args.device,
            tile_size=args.tile_size,
            max_edge=args.max_edge,
            mode=args.mode,
            model_info=model_meta,
        )
        print(
            f"[INFERENCE] Model loaded and ready | "
            f"host={processor_ctx['processor_hostname']} "
            f"user={processor_ctx['processor_username']} "
            f"os={processor_ctx['processor_system']}",
            flush=True,
        )

        reader = threading.Thread(target=terminal_reader, args=(command_q,), daemon=True)
        reader.start()

        pbar = tqdm(videos, desc=f"Bipod Video ({backend_name})", unit="video")
        for video_path in pbar:
            if stop_event.is_set():
                break

            while not command_q.empty():
                cmd = command_q.get_nowait()
                if cmd in {"p", "pause"} and not paused:
                    paused = True
                    pause_started = time.monotonic()
                    resume_event.clear()
                    print("\n[SUPERVISOR] Paused. Model remains loaded.", flush=True)
                elif cmd in {"r", "resume"} and paused:
                    paused = False
                    total_paused += time.monotonic() - pause_started
                    pause_started = None
                    resume_event.set()
                    print("[SUPERVISOR] Resumed.", flush=True)
                elif cmd in {"q", "quit", "stop"}:
                    stop_event.set()
                    resume_event.set()
                    print("\n[SUPERVISOR] Stop requested.", flush=True)

            if stop_event.is_set():
                break

            while paused and not stop_event.is_set():
                time.sleep(SUPERVISOR_POLL_SEC)
                while not command_q.empty():
                    cmd = command_q.get_nowait()
                    if cmd in {"r", "resume"}:
                        paused = False
                        total_paused += time.monotonic() - pause_started
                        pause_started = None
                        resume_event.set()
                        print("[SUPERVISOR] Resumed.", flush=True)
                    elif cmd in {"q", "quit", "stop"}:
                        stop_event.set()
                        resume_event.set()
                if stop_event.is_set():
                    break
            if stop_event.is_set():
                break

            video_rel = os.path.relpath(video_path, source_dir)
            print(f"\n[SUPERVISOR] Starting {video_rel}", flush=True)
            result_q = ctx.Queue(maxsize=1)
            heartbeat_q = ctx.Queue(maxsize=8)
            worker = ctx.Process(
                target=video_worker,
                args=(
                    video_path, video_rel, args, snapshot_dir,
                    forensic_cfg, processor_ctx, priority_rank,
                    request_q, response_q, resume_event, stop_event,
                    result_q, heartbeat_q,
                ),
                name="BipodVideoWorker",
            )
            worker.start()
            last_heartbeat = time.monotonic()
            result = None
            worker_failure = None

            while worker.is_alive() or result is None:
                while not command_q.empty():
                    cmd = command_q.get_nowait()
                    if cmd in {"p", "pause"} and not paused:
                        paused = True
                        pause_started = time.monotonic()
                        resume_event.clear()
                        print("\n[SUPERVISOR] Paused.", flush=True)
                    elif cmd in {"r", "resume"} and paused:
                        paused = False
                        total_paused += time.monotonic() - pause_started
                        pause_started = None
                        last_heartbeat = time.monotonic()
                        resume_event.set()
                        print("[SUPERVISOR] Resumed.", flush=True)
                    elif cmd in {"q", "quit", "stop"}:
                        stop_event.set()
                        resume_event.set()
                        print("\n[SUPERVISOR] Stop requested; finishing current safe checkpoint.", flush=True)

                try:
                    while True:
                        last_heartbeat = max(last_heartbeat, heartbeat_q.get_nowait())
                except queue.Empty:
                    pass

                try:
                    result = result_q.get_nowait()
                except queue.Empty:
                    pass

                if not inference.is_alive():
                    worker_failure = "Persistent inference process exited unexpectedly"
                    stop_event.set()
                    resume_event.set()
                    break

                if result is not None:
                    break

                effective_now = time.monotonic()
                effective_idle = 0.0 if paused else (effective_now - last_heartbeat)
                if effective_idle > args.worker_timeout:
                    worker_failure = (
                        f"Worker heartbeat timeout after {args.worker_timeout:g} seconds"
                    )
                    worker.terminate()
                    break
                if not worker.is_alive():
                    try:
                        result = result_q.get(timeout=1.0)
                    except queue.Empty:
                        worker_failure = f"Worker exited with code {worker.exitcode} without a result"
                    break
                time.sleep(SUPERVISOR_POLL_SEC)

            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)

            if worker_failure:
                failures += 1
                print(f"[ERROR] {video_rel}: {worker_failure}", file=sys.stderr, flush=True)
                append_failure(failure_path, video_rel, "worker_failure", worker_failure)
                if not inference.is_alive():
                    print("[ERROR] Inference engine failed; stopping batch.", file=sys.stderr)
                    exit_code = 1
                    break
                continue

            if result is None:
                failures += 1
                reason = "Worker produced no result"
                append_failure(failure_path, video_rel, "worker_failure", reason)
                continue

            status, events, summary, detail = result
            if status != "success":
                failures += 1
                reason = detail.splitlines()[0] if detail else "Unknown worker error"
                print(f"[SKIP] {video_rel}: {reason}", file=sys.stderr, flush=True)
                append_failure(failure_path, video_rel, "video_processing", detail)
                continue

            for event in events:
                event_writer.writerow(event)
            event_file.flush()

            summary_writer.writerow({
                **summary,
                "class_counts": json.dumps(summary["class_counts"], sort_keys=True),
            })
            summary_file.flush()

            cumulative.update(summary["class_counts"])
            completed += 1
            running_total = sum(cumulative.values())
            running_text = ", ".join(
                f"{name}:{count}" for name, count in cumulative.most_common()
            )
            pbar.set_postfix_str(
                f"{summary['primary_class']} ({summary['total_unique_objects']}) "
                f"| total={running_total} | {running_text}"
            )
            if summary["status"] == "interrupted":
                append_failure(
                    failure_path, video_rel, "interrupted",
                    "Stopped by user; partial track results were saved",
                )
                print(f"[SUPERVISOR] Partial results saved for {video_rel}", flush=True)
                break

        pbar.close()
        print(
            f"\n[SUPERVISOR] Finished. Completed={completed}, failures={failures}, "
            f"objects={sum(cumulative.values())}",
            flush=True,
        )
        print(f"Events: {event_csv}")
        print(f"Summaries: {summary_csv}")
        print(f"Snapshots: {snapshot_dir}")
        return exit_code

    except KeyboardInterrupt:
        print("\n[SUPERVISOR] Keyboard interrupt; requesting graceful shutdown.", flush=True)
        if stop_event is not None:
            stop_event.set()
        if resume_event is not None:
            resume_event.set()
        return 130
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if stop_event is not None:
            stop_event.set()
        if resume_event is not None:
            resume_event.set()

        if worker is not None and worker.is_alive():
            worker.join(timeout=10)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)

        if inference is not None and inference.is_alive():
            try:
                request_q.put(None, timeout=2)
            except Exception:
                pass
            inference.join(timeout=15)
            if inference.is_alive():
                inference.terminate()
                inference.join(timeout=5)

        for handle in (event_file, summary_file):
            if handle is not None:
                try:
                    handle.flush()
                    handle.close()
                except Exception:
                    pass

        for q in (request_q, response_q, ready_q, result_q, heartbeat_q):
            if q is not None:
                try:
                    q.close()
                    q.join_thread()
                except Exception:
                    pass


if __name__ == "__main__":
    import multiprocessing as _mp
    try:
        _mp.set_start_method("spawn" if __import__("os").name == "nt" else None, force=False)
    except RuntimeError:
        pass
    _mp.freeze_support()
    sys.exit(main())