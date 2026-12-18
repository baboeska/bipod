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

PRIORITY = [
    "person", "car", "bus", "truck", "motorcycle", "bicycle", "train", "boat",
    "cow", "sheep", "horse", "bird", "dog", "cat",
]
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


@dataclass
class ForensicConfig:
    enabled: bool = True
    videos_enabled: bool = True
    snapshots_enabled: bool = True
    watermark_enabled: bool = False
    watermark_position: str = "bottom_left"
    watermark_compact: str | bool = "auto"
    watermark_transparency: float = 0.85
    jpeg_quality: int = 90
    jpeg_metadata_enabled: bool = True
    processor_metadata_enabled: bool = True
    snapshot_hash_enabled: bool = True
    source_video_hash_enabled: bool = False
    write_sidecar: bool = True
    origin: dict[str, str] = field(default_factory=dict)


@dataclass
class VideoProvenance:
    source_creation_time: str = ""
    source_creation_time_utc: str = ""
    source_creation_source: str = "filesystem"
    source_video_sha256: str = ""
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "source_creation_time": self.source_creation_time,
            "source_creation_time_utc": self.source_creation_time_utc,
            "source_creation_source": self.source_creation_source,
            "source_video_sha256": self.source_video_sha256,
            **self.extra,
        }


# ---------------------------------------------------------------------------
# Built-in config, provenance, snapshot & sidecar helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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

    if yaml is None:
        raise RuntimeError("PyYAML is required to read YAML config files (pip install PyYAML)")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML config root in {cfg_path}")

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
    raw_gpu = det.get("gpu_index")
    if raw_gpu is not None and str(raw_gpu).strip() != "":
        try:
            out["gpu_index"] = str(int(raw_gpu))
        except (TypeError, ValueError):
            pass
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


def collect_processor_context(
    backend_name: str,
    model_path: str,
    device: str | None = None,
    tile_size: int | None = None,
    max_edge: int | None = None,
    mode: str | None = None,
    model_info: dict | None = None,
) -> dict[str, str]:
    try:
        user = getpass.getuser()
    except Exception:
        user = os.environ.get("USER", "")
    now_local = datetime.now().astimezone()
    info = model_info or {}
    return {
        "processor_hostname": socket.gethostname(),
        "processor_fqdn": socket.getfqdn(),
        "processor_username": user,
        "processor_system": platform.system(),
        "processor_release": platform.release(),
        "processor_machine": platform.machine(),
        "processor_python": platform.python_version(),
        "processing_timezone": str(now_local.tzinfo or ""),
        "backend": info.get("backend", backend_name),
        "device": str(device or DEFAULT_DEVICE),
        "model": info.get("model", os.path.basename(model_path)),
        "precision": str(info.get("precision", "unknown")),
        "model_input_size": str(info.get("model_input_size", f"{tile_size}x{tile_size}" if tile_size else "unknown")),
        "mode": str(mode or ""),
        "max_edge": str(max_edge or ""),
    }


def make_event_id(prefix: str, track_id: int, class_name: str) -> str:
    raw = f"{prefix}:{track_id}:{class_name}:{time.monotonic_ns()}"
    # blake2b is ~3x faster than sha1 for short inputs; same uniqueness
    digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=6).hexdigest()
    return f"evt_{safe_component(prefix, 32)}_t{track_id}_{digest}"


def build_video_provenance(
    container,
    stream,
    video_path: str,
    video_rel: str,
    duration_sec: float | None,
    hash_source_video: bool = False,
) -> VideoProvenance:
    creation_dt: datetime | None = None
    source = "filesystem"

    meta_tags = getattr(container, "metadata", None) or {}
    stream_tags = getattr(stream, "metadata", None) or {}
    raw_ts = (
        meta_tags.get("creation_time")
        or stream_tags.get("creation_time")
        or ""
    )
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            creation_dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
            if creation_dt.tzinfo is None:
                creation_dt = creation_dt.replace(tzinfo=timezone.utc)
            source = "container_metadata"
        except Exception:
            creation_dt = None

    if creation_dt is None:
        try:
            mtime = os.path.getmtime(video_path)
            creation_dt = datetime.fromtimestamp(mtime).astimezone()
            source = "filesystem_mtime"
        except Exception:
            creation_dt = datetime.now().astimezone()

    local_dt = creation_dt.astimezone()
    utc_dt = creation_dt.astimezone(timezone.utc)
    video_sha = _sha256_file(video_path) if hash_source_video else ""

    return VideoProvenance(
        source_creation_time=local_dt.isoformat(timespec="seconds"),
        source_creation_time_utc=utc_dt.isoformat(timespec="seconds"),
        source_creation_source=source,
        source_video_sha256=video_sha,
        extra={
            "video_path": video_path,
            "video_rel": video_rel,
            "duration_sec": round(duration_sec, 3) if duration_sec is not None else None,
        },
    )


def build_snapshot_provenance(
    event_id: str,
    video_prov: VideoProvenance,
    processor_ctx: dict[str, str],
    detection_class: str,
    track_id: int,
    confidence: float,
    detection_timestamp_sec: float,
    snapshot_shape: tuple[int, ...],
) -> dict[str, object]:
    now_local = datetime.now().astimezone()
    h, w = snapshot_shape[:2] if len(snapshot_shape) >= 2 else (0, 0)
    return {
        "event_id": event_id,
        "source_creation_time": video_prov.source_creation_time,
        "source_creation_time_utc": video_prov.source_creation_time_utc,
        "source_creation_source": video_prov.source_creation_source,
        "source_video_sha256": video_prov.source_video_sha256,
        "detection_class": detection_class,
        "track_id": track_id,
        "confidence": round(float(confidence), 4),
        "detection_timestamp_sec": round(float(detection_timestamp_sec), 2),
        "detection_timestamp": f"{float(detection_timestamp_sec):.2f}s",
        "processing_timestamp": now_local.isoformat(timespec="seconds"),
        "processing_timezone": processor_ctx.get("processing_timezone", str(now_local.tzinfo or "")),
        "snapshot_dimensions": f"{w}x{h}",
        "snapshot_sha256": "",
        "backend": processor_ctx.get("backend", ""),
        "model": processor_ctx.get("model", ""),
        "precision": processor_ctx.get("precision", ""),
        "model_input_size": processor_ctx.get("model_input_size", ""),
        "processor_hostname": processor_ctx.get("processor_hostname", ""),
        "processor_username": processor_ctx.get("processor_username", ""),
        "processor_system": processor_ctx.get("processor_system", ""),
    }


def _render_snapshot_watermark(
    crop_bgr: np.ndarray,
    provenance: dict[str, object],
    config: ForensicConfig,
) -> np.ndarray:
    alpha = max(0.0, min(1.0, float(config.watermark_transparency)))
    if alpha <= 0.0 or crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr

    h, w = crop_bgr.shape[:2]
    if config.watermark_compact == "auto":
        compact = min(w, h) < 240
    else:
        compact = bool(config.watermark_compact)

    cls_name = str(provenance.get("detection_class", ""))
    conf_val = provenance.get("confidence", "")
    ts_val = provenance.get("detection_timestamp", "")
    tid_val = provenance.get("track_id", "")

    if compact:
        lines = [f"{cls_name} t{tid_val} ({conf_val})", f"@ {ts_val}"]
    else:
        lines = [
            f"Bipod | {cls_name} (t{tid_val}) conf={conf_val}",
            f"t={ts_val} | {provenance.get('event_id', '')}",
        ]
    lines = [ln.strip() for ln in lines if ln.strip()]
    if not lines:
        return crop_bgr

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    pad_x, pad_y, gap = 6, 4, 2
    items = []
    max_w = 0
    total_h = 0
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        lw = max(1, bbox[2] - bbox[0])
        lh = max(10, bbox[3] - bbox[1])
        items.append((ln, lw, lh))
        max_w = max(max_w, lw)
        total_h += lh
    total_h += gap * max(0, len(items) - 1)

    box_w = min(max(1, w - 4), max_w + pad_x * 2)
    box_h = min(max(1, h - 4), total_h + pad_y * 2)
    margin = 4

    pos = (config.watermark_position or "bottom_left").lower()
    if pos == "top_left":
        x0, y0 = margin, margin
    elif pos == "top_right":
        x0, y0 = max(margin, w - box_w - margin), margin
    elif pos == "bottom_right":
        x0, y0 = max(margin, w - box_w - margin), max(margin, h - box_h - margin)
    else:
        x0, y0 = margin, max(margin, h - box_h - margin)

    draw.rectangle(
        [x0, y0, min(w, x0 + box_w), min(h, y0 + box_h)],
        fill=(15, 18, 22, int(round(alpha * 190))),
    )
    cur_y = y0 + pad_y
    for ln, _lw, lh in items:
        if cur_y + lh > y0 + box_h:
            break
        draw.text((x0 + pad_x, cur_y), ln, fill=(245, 248, 250, 255), font=font)
        cur_y += lh + gap

    out = Image.alpha_composite(pil_img.convert("RGBA"), overlay).convert("RGB")
    return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)


def export_forensic_snapshot(
    snapshot_dir: str,
    filename: str,
    crop_bgr: np.ndarray,
    provenance: dict[str, object],
    config: ForensicConfig,
    subject_box_in_crop=None,
    logger=None,
) -> tuple[bool, str, dict[str, object]]:
    out_img = crop_bgr
    if config.watermark_enabled:
        out_img = _render_snapshot_watermark(crop_bgr, provenance, config)

    out_path = Path(snapshot_dir) / filename
    tmp_path = Path(snapshot_dir) / f".{filename}.tmp"
    quality = max(1, min(100, int(config.jpeg_quality)))

    ok, buf = cv2.imencode(".jpg", out_img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        if logger:
            logger(f"[WARNING] Failed to encode snapshot {out_path}")
        return False, "", provenance

    jpeg_bytes = buf.tobytes()
    if config.jpeg_metadata_enabled:
        try:
            desc = json.dumps(provenance, ensure_ascii=False, separators=(",", ":"))
            with Image.open(BytesIO(jpeg_bytes)) as im:
                exif = im.getexif()
                exif[270] = desc[:60000]
                exif[305] = f"Bipod ({provenance.get('backend', '')})"
                bio = BytesIO()
                im.save(bio, format="JPEG", quality="keep", exif=exif.tobytes())
                jpeg_bytes = bio.getvalue()
        except Exception as exc:
            if logger:
                logger(f"[WARNING] Snapshot EXIF write skipped for {filename}: {exc}")

    tmp_path.write_bytes(jpeg_bytes)
    os.replace(tmp_path, out_path)

    # Perf #7: hash the in-memory bytes rather than re-reading from disk
    snap_sha = hashlib.sha256(jpeg_bytes).hexdigest() if config.snapshot_hash_enabled else ""
    h, w = out_img.shape[:2] if len(out_img.shape) >= 2 else (0, 0)
    updated_prov = dict(provenance)
    updated_prov["snapshot_sha256"] = snap_sha
    updated_prov["snapshot_dimensions"] = f"{w}x{h}"
    return True, snap_sha, updated_prov


def write_jpeg_sidecar(
    jpeg_path: str,
    provenance: dict[str, object],
    extra_fields: dict[str, object] | None = None,
    logger=None,
) -> None:
    try:
        sidecar_path = Path(f"{jpeg_path}.json")
        payload = {
            **provenance,
            **(extra_fields or {}),
        }
        sidecar_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        if logger:
            logger(f"[WARNING] Failed writing sidecar for {jpeg_path}: {exc}")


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
    p.add_argument("--backend", "-b", choices=["auto", "rtx", "ov", "rknn", "vulkan"], default=None)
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
    p.add_argument("--gpu-index", type=int, default=None,
                   help="Vulkan GPU index (default: config detection.gpu_index or 0; "
                        "RX 580 is 1 when Intel UHD is 0)")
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
    if args.backend is None:
        args.backend = cfg_model.get("backend", DEFAULT_BACKEND)
    if args.device is None:
        args.device = cfg_model.get("device", DEFAULT_DEVICE)
    if getattr(args, "gpu_index", None) is None:
        cfg_gpu = cfg_model.get("gpu_index")
        args.gpu_index = int(cfg_gpu) if cfg_gpu is not None else 0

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


def safe_component(value: str, max_len: int = 100) -> str:
    value = re.sub(r"[^A-Za-z0-9_+-]+", "_", value).strip("_+")
    return (value or "unknown")[:max_len]


def unique_video_prefix(video_rel: str) -> str:
    rel = Path(video_rel)
    readable = "_".join(rel.with_suffix("").parts)
    readable = safe_component(readable, 100)
    digest = hashlib.sha1(str(rel).encode("utf-8")).hexdigest()[:10]
    return f"{readable}_{digest}"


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
    p = Path(model_path)
    ext = p.suffix.lower()

    def has_module(name):
        try:
            __import__(name)
            return True
        except ImportError:
            return False

    if ext == ".rknn":
        return "rknn"
    if _is_ncnn_model(model_path):
        if not has_module("ncnn"):
            raise RuntimeError(
                f"Model '{model_path}' is an NCNN model but the 'ncnn' package "
                "is not importable. Install ncnn with Vulkan support or pick another backend."
            )
        return "vulkan"
    if p.is_dir() and any(p.glob("*.xml")):
        return "ov"
    if ext in {".xml", ".onnx"}:
        return "ov"
    if ext in {".trt", ".engine"}:
        return "rtx"
    if has_module("rknnlite.api"):
        return "rknn"
    if has_module("rfdetr"):
        return "rtx"
    if has_module("ultralytics") or has_module("openvino"):
        return "ov"
    raise RuntimeError(
        f"Cannot autodetect backend for '{model_path}'. Specify --backend."
    )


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

def build_backend(backend_name: str, model_path: str, args):
    if backend_name == "rtx":
        from backends.rtx_rfdetr import RtxRfdetrBackend
        return RtxRfdetrBackend(model_path=model_path)
    if backend_name == "ov":
        from backends.ov_yolo import OvYoloBackend
        return OvYoloBackend(model_path=model_path, device=args.device)
    if backend_name == "rknn":
        from backends.rknn_yolo import RknnYoloBackend
        return RknnYoloBackend(model_path=model_path, input_size=args.tile_size)
    if backend_name == "vulkan":
        from backends.vulkan_yolo import VulkanYoloBackend
        input_size = int(getattr(args, "tile_size", 640) or 640)
        gpu_index = int(getattr(args, "gpu_index", 0) or 0)
        return VulkanYoloBackend(
            model_path=model_path,
            input_size=input_size,
            gpu_index=gpu_index,
        )
    raise ValueError(f"Unsupported backend: {backend_name}")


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
        + (f" gpu_index={args.gpu_index}" if backend_name == "vulkan" else "")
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
