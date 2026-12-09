#!/usr/bin/env python3
"""
Bipod Forensic Provenance Module (Unified)

Zero-recompression forensic provenance for exported Bipod JPEG snapshots.
Merges bipod_forensic.py and forensics.py with a single coherent API.

Public entry points:
  - load_bipod_config() / ForensicConfig.from_dict() / .from_args()
  - collect_processor_context() / introspect_detector_metadata()
  - build_video_provenance() / compute_file_sha256()
  - apply_forensic_watermark()
  - inject_jpeg_metadata_bytes()  (lossless, direct JPEG byte injection)
  - export_forensic_snapshot()   (recommended primary pipeline)
  - process_snapshot_with_forensics()  (backward-compat wrapper)
  - make_event_id() / generate_event_id()
  - add_forensic_args()  (CLI integration)

Backward-compatible aliases preserve old forensics.py call sites where possible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import socket
import struct
import uuid
from typing import Any, Mapping, Optional, Tuple

from xml.sax.saxutils import escape as xml_escape

import cv2
import numpy as np

# Optional PIL (legacy path only — not used by zero-recompression path)
try:
    from PIL import Image  # noqa: F401
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BIPOD_SOFTWARE_NAME = "Bipod"
BIPOD_BRAND_NAME = "Bipod"
BIPOD_VIDEO_VERSION = "4.24-forensic"

# Canonical XMP namespace (from bipod_forensic.py — kept for continuity)
XMP_NAMESPACE_URI = "https://github.com/baboeska/bipod-ov/ns/forensic/1.0/"
XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"
EXIF_HEADER = b"Exif\x00\x00"
DEFAULT_CONFIG_FILENAME = "bipod-config.yaml"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ForensicConfig:
    """
    Unified forensic config. Field names follow bipod_forensic.py; aliases
    exist for forensics.py-style access (sha256_snapshot_enabled etc.).
    """
    origin: dict = field(default_factory=dict)
    watermark_enabled: bool = True
    watermark_position: str = "bottom_left"   # bottom_left/right, top_left/right, center
    watermark_compact: str | bool = "auto"    # "auto", True, False, "small", "large"
    snapshot_hash_enabled: bool = True
    source_video_hash_enabled: bool = False
    jpeg_quality: int = 92

    # Unconditional per forensic policy:
    jpeg_metadata_enabled: bool = True
    processor_metadata_enabled: bool = True

    # Optional extras ported from forensics.py (used only by apply_forensic_watermark)
    watermark_transparency: float = 0.72
    watermark_font_size_scale: float = 0.0   # 0.0 = auto (use bipod_forensic heuristics)

    # ---- Property aliases (forensics.py compatibility) -------------------
    @property
    def sha256_snapshot_enabled(self) -> bool:
        return self.snapshot_hash_enabled

    @sha256_snapshot_enabled.setter
    def sha256_snapshot_enabled(self, v: bool) -> None:
        self.snapshot_hash_enabled = bool(v)

    @property
    def sha256_source_enabled(self) -> bool:
        return self.source_video_hash_enabled

    @sha256_source_enabled.setter
    def sha256_source_enabled(self, v: bool) -> None:
        self.source_video_hash_enabled = bool(v)

    @property
    def watermark_bg_dark(self) -> bool:
        return True  # retained for API compatibility

    # ---- Constructors ----------------------------------------------------
    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "ForensicConfig":
        if not raw or not isinstance(raw, Mapping):
            return cls()
        forensic = raw.get("forensic") or raw.get("forensics") or raw
        if not isinstance(forensic, Mapping):
            return cls()

        sha = forensic.get("sha256", {}) if isinstance(forensic.get("sha256"), Mapping) else {}

        pos = str(forensic.get("watermark_position", "bottom_left")).strip().lower()
        if pos not in {"bottom_left", "bottom_right", "top_left", "top_right", "center"}:
            pos = "bottom_left"

        compact_raw = forensic.get("watermark_compact", "auto")
        if isinstance(compact_raw, str):
            val = compact_raw.strip().lower()
            if val in {"true", "1", "yes", "always", "large"}:
                compact: str | bool = True
            elif val in {"false", "0", "no", "never", "small"}:
                compact = False
            else:
                compact = "auto"
        else:
            compact = bool(compact_raw)

        try:
            transparency = float(forensic.get("watermark_transparency", 0.72))
        except (TypeError, ValueError):
            transparency = 0.72
        transparency = max(0.0, min(1.0, transparency))

        try:
            font_scale = float(forensic.get("watermark_font_size_scale", 0.0))
        except (TypeError, ValueError):
            font_scale = 0.0

        origin_raw = forensic.get("origin")
        origin_dict: dict = dict(origin_raw) if isinstance(origin_raw, Mapping) else {}

        return cls(
            origin=origin_dict,
            watermark_enabled=bool(forensic.get("watermark_enabled", True)),
            watermark_position=pos,
            watermark_compact=compact,
            snapshot_hash_enabled=bool(
                sha.get("snapshot_hash_enabled",
                        sha.get("sha256_snapshot_enabled",
                                forensic.get("snapshot_hash_enabled", True)))
            ),
            source_video_hash_enabled=bool(
                sha.get("source_video_hash_enabled",
                        sha.get("sha256_source_enabled",
                                forensic.get("source_video_hash_enabled", False)))
            ),
            jpeg_quality=max(50, min(100, int(forensic.get("jpeg_quality", 92)))),
            jpeg_metadata_enabled=True,
            processor_metadata_enabled=True,
            watermark_transparency=transparency,
            watermark_font_size_scale=max(0.0, font_scale),
        )

    @classmethod
    def from_args(cls, args: Any) -> "ForensicConfig":
        """Build from an argparse Namespace (forensics.py compatibility)."""
        cfg = cls()
        cfg.watermark_enabled = not getattr(args, "forensic_watermark_disabled", False)
        cfg.watermark_position = getattr(args, "forensic_watermark_position", "bottom_left")
        cfg.watermark_compact = getattr(args, "forensic_watermark_compact", "auto")
        cfg.jpeg_metadata_enabled = True
        cfg.snapshot_hash_enabled = getattr(args, "forensic_sha256_snapshot", True)
        cfg.source_video_hash_enabled = getattr(args, "forensic_sha256_source", False)
        try:
            cfg.watermark_transparency = float(
                getattr(args, "forensic_watermark_transparency", 0.72)
            )
        except (TypeError, ValueError):
            pass
        try:
            cfg.watermark_font_size_scale = float(
                getattr(args, "forensic_watermark_font_size_scale", 0.0)
            )
        except (TypeError, ValueError):
            pass
        if cfg.watermark_position == "center":
            # bipod_forensic.py has no "center" — map to bottom_left
            cfg.watermark_position = "bottom_left"
        return cfg


# ---------------------------------------------------------------------------
# Config file resolution / loading
# ---------------------------------------------------------------------------

def resolve_config_path(explicit_path: str | None) -> Path | None:
    if explicit_path:
        p = Path(os.path.expandvars(os.path.expanduser(explicit_path)))
        if not p.is_file():
            raise FileNotFoundError(f"Config file not found: {p}")
        return p
    for candidate in (
        Path.cwd() / DEFAULT_CONFIG_FILENAME,
        Path(__file__).resolve().parent / DEFAULT_CONFIG_FILENAME,
    ):
        if candidate.is_file():
            return candidate
    return None


def load_bipod_config(
    config_path: str | None,
) -> tuple[dict[str, Any], ForensicConfig, Path | None]:
    resolved = resolve_config_path(config_path)
    if resolved is None:
        return {}, ForensicConfig(), None
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            f"PyYAML is required to read {resolved} (pip install pyyaml)"
        ) from exc
    with open(resolved, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Invalid YAML root in {resolved}: expected mapping")
    return loaded, ForensicConfig.from_dict(loaded), resolved


def extract_model_settings_from_config(raw_cfg: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    if not raw_cfg:
        return out

    # NEW: also honour detection: block (AIO compatibility)
    det = raw_cfg.get("detection")
    if isinstance(det, Mapping):
        det_model = det.get("model")
        if isinstance(det_model, str) and det_model.strip():
            out["model"] = det_model.strip()
        elif isinstance(det_model, Mapping):
            for key in ("path", "file", "weights", "name"):
                val = det_model.get(key)
                if isinstance(val, str) and val.strip():
                    out["model"] = val.strip()
                    break
            if isinstance(det_model.get("backend"), str) and det_model["backend"].strip():
                out["backend"] = det_model["backend"].strip().lower()
            if isinstance(det_model.get("device"), str) and det_model["device"].strip():
                out["device"] = det_model["device"].strip()
        if "backend" not in out and isinstance(det.get("backend"), str) and det["backend"].strip():
            out["backend"] = det["backend"].strip().lower()
        if "device" not in out and isinstance(det.get("device"), str) and det["device"].strip():
            out["device"] = det["device"].strip()

    # Existing top-level logic (only fills what detection: didn't set)
    if "model" not in out:
        model_entry = raw_cfg.get("model")
        if isinstance(model_entry, str) and model_entry.strip():
            out["model"] = model_entry.strip()
        elif isinstance(model_entry, Mapping):
            for key in ("path", "file", "weights", "name"):
                val = model_entry.get(key)
                if isinstance(val, str) and val.strip():
                    out["model"] = val.strip()
                    break
            if "backend" not in out and isinstance(model_entry.get("backend"), str) and model_entry["backend"].strip():
                out["backend"] = model_entry["backend"].strip().lower()
            if "device" not in out and isinstance(model_entry.get("device"), str) and model_entry["device"].strip():
                out["device"] = model_entry["device"].strip()

    if "backend" not in out and isinstance(raw_cfg.get("backend"), str) and raw_cfg["backend"].strip():
        out["backend"] = raw_cfg["backend"].strip().lower()
    if "device" not in out and isinstance(raw_cfg.get("device"), str) and raw_cfg["device"].strip():
        out["device"] = raw_cfg["device"].strip()

    return out


# ---------------------------------------------------------------------------
# Processor / model runtime provenance
# ---------------------------------------------------------------------------

def collect_processor_context(
    backend_name: str,
    model_path: str,
    device: str = "AUTO",
    tile_size: int = 640,
    max_edge: int = 1920,
    mode: str = "auto",
    model_info: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    info = dict(model_info or {})
    try:
        hostname = socket.gethostname() or platform.node() or "unknown"
    except Exception:
        hostname = "unknown"
    try:
        fqdn = socket.getfqdn() or hostname
    except Exception:
        fqdn = hostname
    try:
        username = (
            getpass.getuser()
            or os.environ.get("USER")
            or os.environ.get("USERNAME")
            or "unknown"
        )
    except Exception:
        username = "unknown"

    now_local = datetime.now().astimezone()
    tz_name = now_local.tzname() or "unknown"
    tz_offset = now_local.strftime("%z")
    if tz_offset and len(tz_offset) == 5:
        tz_offset = f"{tz_offset[:3]}:{tz_offset[3:]}"
    tz_display = f"{tz_name} (UTC{tz_offset})" if tz_offset else tz_name

    model_file = Path(model_path)
    model_name = str(info.get("model_name") or model_file.name or "unknown")
    precision = str(info.get("precision") or _infer_model_precision(model_file))
    input_size = str(info.get("input_size") or f"{tile_size}x{tile_size}")

    return {
        "software": BIPOD_SOFTWARE_NAME,
        "brand": BIPOD_BRAND_NAME,
        "software_version": BIPOD_VIDEO_VERSION,
        "backend": str(info.get("backend") or backend_name),
        "device": str(info.get("device") or device),
        "model": model_name,
        "model_path": str(model_file),
        "precision": precision,
        "model_input_size": input_size,
        "inference_mode": str(mode),
        "max_edge": str(max_edge),
        "processor_hostname": hostname,
        "processor_fqdn": fqdn,
        "processor_username": username,
        "processor_system": platform.system() or "unknown",
        "processor_release": platform.release() or "unknown",
        "processor_machine": platform.machine() or "unknown",
        "processor_python": platform.python_version(),
        "processing_timezone": tz_display,
        "processing_timezone_offset": tz_offset or "unknown",
    }


def _infer_model_precision(model_file: Path) -> str:
    stem = model_file.stem.lower()
    for token, label in (
        ("int8", "INT8"), ("fp16", "FP16"), ("f16", "FP16"),
        ("fp32", "FP32"), ("f32", "FP32"), ("bf16", "BF16"), ("int4", "INT4"),
    ):
        if token in stem:
            return label
    if model_file.is_dir():
        for xml_file in model_file.glob("*.xml"):
            xml_stem = xml_file.stem.lower()
            for token, label in (("int8", "INT8"), ("fp16", "FP16"), ("fp32", "FP32")):
                if token in xml_stem:
                    return label
    return "unknown"


def introspect_detector_metadata(
    detector: Any, backend_name: str, model_path: str, default_size: int
) -> dict[str, str]:
    meta: dict[str, str] = {
        "backend": backend_name,
        "model_name": Path(model_path).name,
        "precision": _infer_model_precision(Path(model_path)),
        "input_size": f"{default_size}x{default_size}",
    }
    try:
        for attr in ("model_name", "name"):
            val = getattr(detector, attr, None)
            if isinstance(val, str) and val.strip():
                meta["model_name"] = val.strip()
                break
        for attr in ("precision", "dtype", "quantization"):
            val = getattr(detector, attr, None)
            if isinstance(val, str) and val.strip():
                meta["precision"] = val.strip().upper()
                break
        for attr in ("input_size", "imgsz", "input_shape"):
            val = getattr(detector, attr, None)
            if isinstance(val, int) and val > 0:
                meta["input_size"] = f"{val}x{val}"
                break
            if isinstance(val, (tuple, list)) and len(val) >= 2:
                nums = [int(x) for x in val if isinstance(x, (int, np.integer)) and int(x) > 32]
                if len(nums) >= 2:
                    meta["input_size"] = f"{nums[-2]}x{nums[-1]}"
                    break
    except Exception:
        pass
    return meta


# ---------------------------------------------------------------------------
# Video provenance (timestamp + hashing)
# ---------------------------------------------------------------------------

@dataclass
class VideoProvenance:
    source_filename: str
    source_relpath: str
    source_creation_time: str = "unknown"
    source_creation_time_utc: str = "unknown"
    source_creation_timezone: str = "unknown"
    source_creation_source: str = "unknown"
    source_video_sha256: str = ""
    container_format: str = "unknown"
    duration_sec: float | None = None


_ISO_TS_PATTERNS = [
    re.compile(
        r"^(?P<dt>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?)"
        r"(?P<tz>Z|[+-]\d{2}:?\d{2})?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?P<y>\d{4})(?P<m>\d{2})(?P<d>\d{2})[T ](?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})"
        r"(?P<tz>Z|[+-]\d{2}:?\d{2})?$",
        re.IGNORECASE,
    ),
]

_FILENAME_TS_PATTERNS = [
    re.compile(
        r"(?<!\d)(?P<y>20\d{2})[-_]?(?P<m>0[1-9]|1[0-2])[-_]?(?P<d>[0-2]\d|3[01])"
        r"[T _-](?P<H>[01]\d|2[0-3])[-_:]?(?P<M>[0-5]\d)[-_:]?(?P<S>[0-5]\d)(?!\d)"
    ),
]


def parse_timestamp_string(raw: str) -> tuple[str, str, str] | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or text.startswith("0000-00-00") or text.startswith("1904-01-01T00:00:00"):
        return None
    m = _ISO_TS_PATTERNS[0].match(text)
    if m:
        dt_part = m.group("dt").replace(" ", "T")
        tz_part = m.group("tz")
        iso_candidate = f"{dt_part}{'+00:00' if tz_part and tz_part.upper() == 'Z' else (tz_part or '')}"
        try:
            dt = datetime.fromisoformat(iso_candidate)
        except ValueError:
            return None
        if dt.year < 1980 or dt.year > 2100:
            return None
        if dt.tzinfo is not None:
            utc_dt = dt.astimezone(timezone.utc)
            tz_label = "UTC" if tz_part and tz_part.upper() == "Z" else (tz_part or dt.tzname() or "unknown")
            return dt.isoformat(timespec="seconds"), utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"), tz_label
        return dt.strftime("%Y-%m-%dT%H:%M:%S"), "unknown", "unspecified"

    m2 = _ISO_TS_PATTERNS[1].match(text)
    if m2:
        tz_part = m2.group("tz")
        base = f"{m2.group('y')}-{m2.group('m')}-{m2.group('d')}T{m2.group('H')}:{m2.group('M')}:{m2.group('S')}"
        return parse_timestamp_string(f"{base}{tz_part or ''}")
    return None


def extract_video_creation_timestamp(
    container: Any, stream: Any, video_path: str
) -> tuple[str, str, str, str]:
    candidate_keys = (
        "com.apple.quicktime.creationdate",
        "creation_time", "creation_date", "date", "datetime",
    )
    container_meta = {str(k).lower(): str(v) for k, v in (getattr(container, "metadata", None) or {}).items()}
    for key in candidate_keys:
        if key in container_meta:
            parsed = parse_timestamp_string(container_meta[key])
            if parsed is not None:
                orig, utc, tz = parsed
                return orig, utc, tz, f"container_metadata:{key}"

    stream_meta = {str(k).lower(): str(v) for k, v in (getattr(stream, "metadata", None) or {}).items()}
    for key in candidate_keys:
        if key in stream_meta:
            parsed = parse_timestamp_string(stream_meta[key])
            if parsed is not None:
                orig, utc, tz = parsed
                return orig, utc, tz, f"stream_metadata:{key}"

    stem = Path(video_path).stem
    for pat in _FILENAME_TS_PATTERNS:
        m = pat.search(stem)
        if m:
            try:
                dt = datetime(
                    int(m.group("y")), int(m.group("m")), int(m.group("d")),
                    int(m.group("H")), int(m.group("M")), int(m.group("S")),
                )
                if 1980 <= dt.year <= 2100:
                    return dt.strftime("%Y-%m-%dT%H:%M:%S"), "unknown", "unspecified", "filename_pattern"
            except ValueError:
                pass
    return "unknown", "unknown", "unknown", "unknown"


def compute_file_sha256(file_path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# Alias (forensics.py compatibility)
def compute_sha256_file(filepath: str) -> Optional[str]:
    try:
        return compute_file_sha256(filepath)
    except Exception:
        return None


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_video_provenance(
    container: Any, stream: Any, video_path: str, video_rel: str,
    duration_sec: float | None, hash_source_video: bool = False,
) -> VideoProvenance:
    orig_ts, utc_ts, tz_label, ts_source = extract_video_creation_timestamp(
        container, stream, video_path
    )
    fmt_name = "unknown"
    try:
        if getattr(container, "format", None) and getattr(container.format, "name", None):
            fmt_name = str(container.format.name)
    except Exception:
        pass
    video_hash = compute_file_sha256(video_path) if hash_source_video else ""
    return VideoProvenance(
        source_filename=os.path.basename(video_path),
        source_relpath=video_rel,
        source_creation_time=orig_ts,
        source_creation_time_utc=utc_ts,
        source_creation_timezone=tz_label,
        source_creation_source=ts_source,
        source_video_sha256=video_hash,
        container_format=fmt_name,
        duration_sec=duration_sec,
    )


def format_video_offset(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    rem = sec - (hours * 3600 + minutes * 60)
    return f"{hours:02d}:{minutes:02d}:{rem:05.2f}"


# ---------------------------------------------------------------------------
# Visible forensic watermark
# ---------------------------------------------------------------------------

def _choose_watermark_corner(
    img_w: int, img_h: int, preferred: str,
    subject_box: tuple[int, int, int, int] | None,
) -> str:
    if subject_box is None:
        return preferred
    sx1, sy1, sx2, sy2 = subject_box
    cx = 0.5 * (sx1 + sx2)
    cy = 0.5 * (sy1 + sy2)
    clearances = {
        "bottom_left": (img_h - sy2) + sx1,
        "bottom_right": (img_h - sy2) + (img_w - sx2),
        "top_left": sy1 + sx1,
        "top_right": sy1 + (img_w - sx2),
    }
    if abs(cx - img_w * 0.5) < img_w * 0.15 and abs(cy - img_h * 0.5) < img_h * 0.15:
        return preferred
    pref_score = clearances.get(preferred, 0)
    best_corner = max(clearances, key=clearances.get)
    if clearances[best_corner] > pref_score + max(12, int(min(img_w, img_h) * 0.12)):
        return best_corner
    return preferred


def apply_forensic_watermark(
    image_bgr: np.ndarray,
    meta: Mapping[str, Any],
    config: ForensicConfig,
    subject_box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    if not config.watermark_enabled:
        return image_bgr

    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    if w < 48 or h < 24:
        return canvas

    short_edge = min(w, h)
    if config.watermark_compact == "auto":
        compact = w < 360 or h < 220
    else:
        compact = bool(config.watermark_compact)

    cls_name = str(meta.get("detection_class", "unknown"))
    tid = meta.get("track_id", "?")
    conf = float(meta.get("confidence", 0.0))
    event_id = str(meta.get("event_id", ""))
    src_file = str(meta.get("source_filename", "unknown"))
    src_created = str(meta.get("source_creation_time", "unknown"))
    det_ts = str(meta.get("detection_timestamp", "00:00:00.00"))
    det_sec = float(meta.get("detection_timestamp_sec", 0.0))

    short_event = event_id[:12] if len(event_id) > 12 else event_id
    short_file = src_file if len(src_file) <= 28 else f"{src_file[:25]}..."

    if compact:
        if w < 180 or h < 110:
            lines = [
                f"BIPOD {cls_name} #{tid} {conf:.2f} @{det_sec:.1f}s",
                f"{short_event}",
            ]
        else:
            created_tag = src_created if src_created != "unknown" else "ts:unknown"
            lines = [
                f"BIPOD | {cls_name} #{tid} ({conf:.2f}) | {short_event}",
                f"{short_file} | @{det_ts} | {created_tag}",
            ]
    else:
        created_tag = f"Created: {src_created}" if src_created != "unknown" else "Created: unknown"
        lines = [
            f"BIPOD | {cls_name.upper()} | Track #{tid} | Conf {conf:.2f} | ID {event_id}",
            f"Src: {short_file} | Offset: {det_ts} ({det_sec:.2f}s) | {created_tag}",
        ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    if config.watermark_font_size_scale > 0:
        # forensics.py-style explicit scale
        base_scale = max(0.20, min(2.0, short_edge * config.watermark_font_size_scale))
    else:
        base_scale = max(0.28, min(0.62, short_edge / 720.0))
    thickness = 1 if base_scale < 0.52 else 2
    pad_x = max(4, int(round(base_scale * 12)))
    pad_y = max(3, int(round(base_scale * 10)))
    line_gap = max(2, int(round(base_scale * 7)))
    margin = max(3, int(round(short_edge * 0.015)))

    max_box_w = max(40, w - 2 * margin)
    scale = base_scale

    for _ in range(16):
        sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
        needed_w = max(sz[0] for sz in sizes) + 2 * pad_x
        needed_h = sum(sz[1] for sz in sizes) + line_gap * (len(lines) - 1) + 2 * pad_y
        if needed_w <= max_box_w and needed_h <= max(20, int(h * 0.45)):
            break
        scale *= 0.86
        thickness = 1
        pad_x = max(3, int(round(scale * 10)))
        pad_y = max(2, int(round(scale * 8)))
        line_gap = max(2, int(round(scale * 6)))

    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    if max(sz[0] for sz in sizes) + 2 * pad_x > max_box_w:
        trimmed = []
        for line in lines:
            cur = line
            while len(cur) > 4 and cv2.getTextSize(cur, font, scale, thickness)[0][0] + 2 * pad_x > max_box_w:
                cur = cur[:-1]
            trimmed.append(cur)
        lines = trimmed
        sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]

    box_w = min(w - 2 * margin, max(sz[0] for sz in sizes) + 2 * pad_x)
    box_h = min(h - 2 * margin, sum(sz[1] for sz in sizes) + line_gap * (len(lines) - 1) + 2 * pad_y)
    if box_w <= 4 or box_h <= 4:
        return canvas

    # "center" only from forensics.py CLI; map to bottom_left at config time
    corner = _choose_watermark_corner(w, h, config.watermark_position, subject_box)
    if corner == "top_left":
        x1, y1 = margin, margin
    elif corner == "top_right":
        x1, y1 = max(margin, w - margin - box_w), margin
    elif corner == "bottom_right":
        x1, y1 = max(margin, w - margin - box_w), max(margin, h - margin - box_h)
    else:
        x1, y1 = margin, max(margin, h - margin - box_h)

    x2 = min(w, x1 + box_w)
    y2 = min(h, y1 + box_h)

    roi = canvas[y1:y2, x1:x2]
    dark = np.full_like(roi, (14, 16, 20), dtype=np.uint8)
    # Foreground text stays fully opaque; only the box respects transparency
    box_alpha = max(0.0, min(1.0, 1.0 - config.watermark_transparency)) if config.watermark_transparency != 0.72 else 0.72
    cv2.addWeighted(dark, box_alpha, roi, 1.0 - box_alpha, 0.0, dst=roi)
    cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (80, 210, 255), 1, lineType=cv2.LINE_AA)

    cursor_y = y1 + pad_y
    for line, (_, line_h) in zip(lines, sizes):
        baseline_y = min(y2 - 2, cursor_y + line_h)
        cv2.putText(canvas, line, (x1 + pad_x + 1, baseline_y + 1),
                    font, scale, (0, 0, 0), thickness, lineType=cv2.LINE_AA)
        cv2.putText(canvas, line, (x1 + pad_x, baseline_y),
                    font, scale, (245, 248, 252), thickness, lineType=cv2.LINE_AA)
        cursor_y += line_h + line_gap
    return canvas


# ---------------------------------------------------------------------------
# Zero-recompression JPEG APP1 EXIF + XMP injection
# ---------------------------------------------------------------------------

def _build_exif_app1_segment(meta: Mapping[str, Any]) -> bytes:
    software = str(meta.get("software", BIPOD_SOFTWARE_NAME))
    brand = str(meta.get("brand", BIPOD_BRAND_NAME))
    proc_dt_exif = str(meta.get("processing_timestamp_exif", "1970:01:01 00:00:00"))
    orig_dt_exif = str(meta.get("source_creation_time_exif") or proc_dt_exif)

    summary_desc = (
        f"Bipod Forensic | event={meta.get('event_id', '')} | "
        f"class={meta.get('detection_class', '')} | track={meta.get('track_id', '')} | "
        f"conf={meta.get('confidence', '')} | src={meta.get('source_filename', '')} | "
        f"offset={meta.get('detection_timestamp', '')}"
    )
    user_comment_json = json.dumps(
        {
            "software": software, "brand": brand,
            "event_id": meta.get("event_id"),
            "source_filename": meta.get("source_filename"),
            "source_creation_time": meta.get("source_creation_time"),
            "source_creation_time_utc": meta.get("source_creation_time_utc"),
            "detection_timestamp": meta.get("detection_timestamp"),
            "processing_timestamp": meta.get("processing_timestamp"),
            "processing_timezone": meta.get("processing_timezone"),
            "detection_class": meta.get("detection_class"),
            "track_id": meta.get("track_id"),
            "confidence": meta.get("confidence"),
            "backend": meta.get("backend"),
            "model": meta.get("model"),
            "precision": meta.get("precision"),
            "model_input_size": meta.get("model_input_size"),
            "snapshot_dimensions": meta.get("snapshot_dimensions"),
            "processor_hostname": meta.get("processor_hostname"),
            "processor_fqdn": meta.get("processor_fqdn"),
            "processor_username": meta.get("processor_username"),
            "processor_system": meta.get("processor_system"),
            "processor_release": meta.get("processor_release"),
            "processor_machine": meta.get("processor_machine"),
            "processor_python": meta.get("processor_python"),
        },
        separators=(",", ":"), ensure_ascii=True,
    )

    tiff_header = b"II" + struct.pack("<HI", 42, 8)

    ifd0_specs = [
        (0x010E, 2, summary_desc.encode("ascii", errors="replace") + b"\x00"),
        (0x010F, 2, brand.encode("ascii", errors="replace") + b"\x00"),
        (0x0110, 2, f"{software} {meta.get('model', '')}".strip().encode("ascii", errors="replace") + b"\x00"),
        (0x0131, 2, f"{software} {meta.get('software_version', '')}".strip().encode("ascii", errors="replace") + b"\x00"),
        (0x0132, 2, proc_dt_exif.encode("ascii", errors="replace") + b"\x00"),
    ]
    exif_sub_specs = [
        (0x9003, 2, orig_dt_exif.encode("ascii", errors="replace") + b"\x00"),
        (0x9004, 2, proc_dt_exif.encode("ascii", errors="replace") + b"\x00"),
        (0x9286, 7, b"ASCII\x00\x00\x00" + user_comment_json.encode("ascii", errors="replace")),
    ]

    num_ifd0 = len(ifd0_specs) + 1
    ifd0_size = 2 + num_ifd0 * 12 + 4
    ifd0_data_offset = 8 + ifd0_size

    ifd0_data = bytearray()
    ifd0_entries = []
    for tag, ftype, payload in sorted(ifd0_specs, key=lambda item: item[0]):
        count = len(payload)
        if count <= 4:
            val_bytes = payload.ljust(4, b"\x00")
        else:
            ptr = ifd0_data_offset + len(ifd0_data)
            val_bytes = struct.pack("<I", ptr)
            ifd0_data.extend(payload)
            if len(ifd0_data) % 2:
                ifd0_data.append(0)
        ifd0_entries.append(struct.pack("<HHI", tag, ftype, count) + val_bytes)

    exif_sub_offset = ifd0_data_offset + len(ifd0_data)
    ifd0_entries.append(struct.pack("<HHII", 0x8769, 4, 1, exif_sub_offset))
    ifd0_entries.sort(key=lambda raw_entry: struct.unpack("<H", raw_entry[:2])[0])

    ifd0_bytes = struct.pack("<H", num_ifd0) + b"".join(ifd0_entries) + struct.pack("<I", 0)

    num_sub = len(exif_sub_specs)
    sub_size = 2 + num_sub * 12 + 4
    sub_data_offset = exif_sub_offset + sub_size
    sub_data = bytearray()
    sub_entries = []
    for tag, ftype, payload in sorted(exif_sub_specs, key=lambda item: item[0]):
        count = len(payload)
        if count <= 4:
            val_bytes = payload.ljust(4, b"\x00")
        else:
            ptr = sub_data_offset + len(sub_data)
            val_bytes = struct.pack("<I", ptr)
            sub_data.extend(payload)
            if len(sub_data) % 2:
                sub_data.append(0)
        sub_entries.append(struct.pack("<HHI", tag, ftype, count) + val_bytes)

    sub_bytes = struct.pack("<H", num_sub) + b"".join(sub_entries) + struct.pack("<I", 0)
    tiff_payload = tiff_header + ifd0_bytes + bytes(ifd0_data) + sub_bytes + bytes(sub_data)
    app1_body = EXIF_HEADER + tiff_payload
    if len(app1_body) + 2 > 65535:
        raise ValueError("EXIF APP1 segment exceeds 64KB JPEG limit")
    return b"\xff\xe1" + struct.pack(">H", len(app1_body) + 2) + app1_body


def _build_xmp_app1_segment(meta: Mapping[str, Any]) -> bytes:
    ordered_fields = [
        ("Software", meta.get("software", BIPOD_SOFTWARE_NAME)),
        ("Brand", meta.get("brand", BIPOD_BRAND_NAME)),
        ("SoftwareVersion", meta.get("software_version", BIPOD_VIDEO_VERSION)),
        ("EventID", meta.get("event_id", "")),
        ("SourceFilename", meta.get("source_filename", "unknown")),
        ("SourceRelativePath", meta.get("source_relpath", "unknown")),
        ("SourceCreationTime", meta.get("source_creation_time", "unknown")),
        ("SourceCreationTimeUTC", meta.get("source_creation_time_utc", "unknown")),
        ("SourceCreationTimezone", meta.get("source_creation_timezone", "unknown")),
        ("SourceCreationTimestampSource", meta.get("source_creation_source", "unknown")),
        ("SourceVideoSHA256", meta.get("source_video_sha256", "")),
        ("DetectionTimestamp", meta.get("detection_timestamp", "00:00:00.00")),
        ("DetectionTimestampSec", meta.get("detection_timestamp_sec", "")),
        ("ProcessingTimestamp", meta.get("processing_timestamp", "")),
        ("ProcessingTimezone", meta.get("processing_timezone", "")),
        ("DetectionClass", meta.get("detection_class", "unknown")),
        ("TrackID", meta.get("track_id", "")),
        ("Confidence", meta.get("confidence", "")),
        ("Backend", meta.get("backend", "unknown")),
        ("Device", meta.get("device", "AUTO")),
        ("Model", meta.get("model", "unknown")),
        ("Precision", meta.get("precision", "unknown")),
        ("ModelInputSize", meta.get("model_input_size", "unknown")),
        ("SnapshotDimensions", meta.get("snapshot_dimensions", "unknown")),
        ("ProcessorHostname", meta.get("processor_hostname", "unknown")),
        ("ProcessorFQDN", meta.get("processor_fqdn", "unknown")),
        ("ProcessorUsername", meta.get("processor_username", "unknown")),
        ("ProcessorSystem", meta.get("processor_system", "unknown")),
        ("ProcessorRelease", meta.get("processor_release", "unknown")),
        ("ProcessorMachine", meta.get("processor_machine", "unknown")),
        ("ProcessorPython", meta.get("processor_python", "unknown")),
        ("SnapshotSHA256", meta.get("snapshot_sha256", "")),
        ("OriginSite",     meta.get("origin_site", "")),
        ("OriginOperator", meta.get("origin_operator", "")),
        ("OriginLocation", meta.get("origin_location", "")),
    ]
    xml_tags = "\n".join(
        f"      <bipod:{tag}>{xml_escape(str(val))}</bipod:{tag}>"
        for tag, val in ordered_fields
        if val is not None and str(val) != ""
    )
    xmp_xml = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        '  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '    <rdf:Description rdf:about=""\n'
        '        xmlns:xmp="http://ns.adobe.com/xap/1.0/"\n'
        '        xmlns:dc="http://purl.org/dc/elements/1.1/"\n'
        f'        xmlns:bipod="{XMP_NAMESPACE_URI}">\n'
        f'      <xmp:CreatorTool>{xml_escape(str(meta.get("software", BIPOD_SOFTWARE_NAME)))}</xmp:CreatorTool>\n'
        f'      <xmp:CreateDate>{xml_escape(str(meta.get("processing_timestamp", "")))}</xmp:CreateDate>\n'
        f'{xml_tags}\n'
        '    </rdf:Description>\n'
        '  </rdf:RDF>\n'
        '</x:xmpmeta>\n'
        '<?xpacket end="w"?>'
    ).encode("utf-8")
    app1_body = XMP_HEADER + xmp_xml
    if len(app1_body) + 2 > 65535:
        raise ValueError("XMP APP1 segment exceeds 64KB JPEG limit")
    return b"\xff\xe1" + struct.pack(">H", len(app1_body) + 2) + app1_body


def inject_jpeg_metadata_bytes(jpeg_bytes: bytes, meta: Mapping[str, Any]) -> bytes:
    if len(jpeg_bytes) < 4 or jpeg_bytes[:2] != b"\xff\xd8":
        raise ValueError("Invalid JPEG bitstream: missing SOI marker")
    exif_seg = _build_exif_app1_segment(meta)
    xmp_seg = _build_xmp_app1_segment(meta)
    insert_pos = 2
    if len(jpeg_bytes) >= 6 and jpeg_bytes[2:4] == b"\xff\xe0":
        seg_len = struct.unpack(">H", jpeg_bytes[4:6])[0]
        if 2 + 2 + seg_len <= len(jpeg_bytes):
            insert_pos = 2 + 2 + seg_len
    return jpeg_bytes[:insert_pos] + exif_seg + xmp_seg + jpeg_bytes[insert_pos:]

# ---------------------------------------------------------------------------
# Zero-recompression JPEG metadata *extraction* + verification
# ---------------------------------------------------------------------------

def extract_jpeg_metadata_bytes(jpeg_bytes: bytes) -> dict[str, Any]:
    """
    Parse APP1 EXIF + XMP segments out of a JPEG bitstream.

    Returns a flat dict with two flavours of key:
      * XMP <bipod:Tag> values, keyed by tag name (e.g. "ProcessorHostname").
      * "UserCommentJSON" — the parsed EXIF UserComment JSON, if present.

    Returns {} if the JPEG is malformed or carries no Bipod metadata.
    Safe on arbitrary JPEGs — never raises.
    """
    result: dict[str, Any] = {}
    if not jpeg_bytes or len(jpeg_bytes) < 4 or jpeg_bytes[:2] != b"\xff\xd8":
        return result

    pos = 2
    n = len(jpeg_bytes)
    exif_payload: bytes | None = None
    xmp_payload: bytes | None = None

    while pos + 4 <= n:
        if jpeg_bytes[pos] != 0xFF:
            break
        marker = jpeg_bytes[pos + 1]
        if marker in (0xD8, 0xD9):          # SOI/EOI
            pos += 2
            continue
        if marker == 0xDA:                   # SOS — image data starts
            break
        seg_len = struct.unpack(">H", jpeg_bytes[pos + 2:pos + 4])[0]
        seg_start = pos + 4
        seg_end = seg_start + seg_len - 2
        if seg_len < 2 or seg_end > n:
            break
        payload = jpeg_bytes[seg_start:seg_end]
        if marker == 0xE1:
            if payload.startswith(EXIF_HEADER):
                exif_payload = payload[len(EXIF_HEADER):]
            elif payload.startswith(XMP_HEADER):
                xmp_payload = payload[len(XMP_HEADER):]
        pos = seg_end

    # --- XMP extraction ---------------------------------------------------
    if xmp_payload:
        text = xmp_payload.decode("utf-8", errors="replace")
        tags = (
            "Software", "Brand", "SoftwareVersion", "EventID",
            "SourceFilename", "SourceRelativePath",
            "SourceCreationTime", "SourceCreationTimeUTC",
            "SourceCreationTimezone", "SourceCreationTimestampSource",
            "SourceVideoSHA256",
            "DetectionTimestamp", "DetectionTimestampSec",
            "ProcessingTimestamp", "ProcessingTimezone",
            "DetectionClass", "TrackID", "Confidence",
            "Backend", "Device", "Model", "Precision",
            "ModelInputSize", "SnapshotDimensions", "SnapshotSHA256",
            "ProcessorHostname", "ProcessorFQDN", "ProcessorUsername",
            "ProcessorSystem", "ProcessorRelease", "ProcessorMachine",
            "ProcessorPython",
            "OriginSite", "OriginOperator", "OriginLocation",
        )
        for tag in tags:
            m = re.search(
                rf"<bipod:{tag}>(.*?)</bipod:{tag}>", text, re.DOTALL
            )
            if m:
                result[tag] = m.group(1)

    # --- EXIF UserComment JSON -------------------------------------------
    if exif_payload:
        try:
            # The UserComment tag (0x9286) payload begins with an 8-byte
            # character-code header: "ASCII\x00\x00\x00".
            idx = exif_payload.find(b"ASCII\x00\x00\x00")
            if idx >= 0:
                json_start = exif_payload.find(b"{", idx)
                if json_start >= 0:
                    # The JSON is self-delimiting; trim at first NUL.
                    candidate = exif_payload[json_start:].split(b"\x00")[0]
                    result["UserCommentJSON"] = json.loads(
                        candidate.decode("ascii", errors="replace")
                    )
        except Exception:
            # Malformed UserComment must never break verification
            pass

    return result


def verify_jpeg_snapshot(
    file_path: str,
    expected_sha256: Optional[str] = None,
) -> tuple[bool, str]:
    """
    Verify an exported Bipod JPEG snapshot.

    Checks (in order):
      1. File exists and is a valid JPEG (SOI marker).
      2. Bipod XMP or EXIF metadata is present.
      3. If `expected_sha256` is supplied, recomputed file hash matches it.
      4. If the JPEG embeds a non-empty <bipod:SnapshotSHA256>, it matches.

    `expected_sha256` is meant to come from an external ledger:
      * bipod-image.py   → sorted_ledger.csv `dest_sha256` column
      * bipod-video.py   → events.csv `snapshot_sha256` column
      * bipod-live.py    → SQLite `events.objects` tail or tracks.csv

    Returns (ok, message). Message is a single line, human readable.
    """
    p = Path(file_path)
    try:
        data = p.read_bytes()
    except OSError as exc:
        return False, f"cannot read file: {exc}"

    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return False, "not a JPEG (missing SOI marker)"

    meta = extract_jpeg_metadata_bytes(data)
    if not meta:
        return False, "no Bipod XMP/EXIF metadata found"

    actual_sha = hashlib.sha256(data).hexdigest()

    # External expected hash (from ledger)
    if expected_sha256:
        exp = expected_sha256.strip().lower()
        if exp and exp != actual_sha:
            return False, (
                f"sha256 mismatch vs ledger: "
                f"expected {exp[:16]}… got {actual_sha[:16]}…"
            )

    # Embedded hash (self-consistency)
    embedded = str(meta.get("SnapshotSHA256") or "").strip()
    if embedded and embedded.lower() != actual_sha:
        return False, (
            f"embedded SnapshotSHA256 mismatch: "
            f"XMP says {embedded[:16]}…, file is {actual_sha[:16]}…"
        )

    # Identity tags — report what we found, don't fail if any are missing
    id_bits = []
    for k in ("ProcessorHostname", "ProcessorUsername", "ProcessorSystem"):
        v = str(meta.get(k) or "").strip()
        if v:
            id_bits.append(f"{k}={v}")
    for k in ("OriginSite", "OriginOperator", "OriginLocation"):
        v = str(meta.get(k) or "").strip()
        if v:
            id_bits.append(f"{k}={v}")
    id_summary = ", ".join(id_bits) if id_bits else "no identity tags"

    return True, f"OK (sha256={actual_sha[:16]}…; {id_summary})"
# ---------------------------------------------------------------------------
# Event ID helpers (both naming conventions)
# ---------------------------------------------------------------------------

def make_event_id(video_prefix: str, track_id: int, class_name: str) -> str:
    """Short, deterministic event ID (bipod_forensic.py form)."""
    raw = f"{video_prefix}:{int(track_id)}:{class_name}".encode("utf-8")
    short_digest = hashlib.sha256(raw).hexdigest()[:12]
    return f"bipod-{video_prefix}-t{int(track_id)}-{short_digest}"


def generate_event_id(
    video_rel: str,
    track_id: int,
    timestamp: float,
    format_string: str = "{video}_{track}_{timestamp}",
) -> str:
    """Legacy forensics.py generator (retained for backward compat)."""
    try:
        result = format_string
        result = result.replace("{video}", video_rel.replace("/", "_"))
        result = result.replace("{track}", str(track_id))
        result = result.replace("{timestamp}", f"{timestamp:.6f}")
        result = result.replace(" ", "_").replace(":", "_").replace(".", "_")
        return result
    except Exception:
        return f"event_{track_id}_{int(timestamp)}"


# ---------------------------------------------------------------------------
# Provenance record builder
# ---------------------------------------------------------------------------

def _iso_to_exif_datetime(iso_str: str) -> str | None:
    if not iso_str or iso_str == "unknown":
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})", iso_str)
    if not m:
        return None
    return f"{m.group(1)}:{m.group(2)}:{m.group(3)} {m.group(4)}:{m.group(5)}:{m.group(6)}"


def build_snapshot_provenance(
    *,
    event_id: str,
    video_prov: VideoProvenance,
    processor_ctx: Mapping[str, str],
    detection_class: str,
    track_id: int,
    confidence: float,
    detection_timestamp_sec: float,
    snapshot_shape: tuple[int, ...],
) -> dict[str, Any]:
    snap_h, snap_w = int(snapshot_shape[0]), int(snapshot_shape[1])
    now_local = datetime.now().astimezone()
    proc_iso = now_local.isoformat(timespec="seconds")
    proc_exif = now_local.strftime("%Y:%m:%d %H:%M:%S")

    record: dict[str, Any] = dict(processor_ctx)
    record.update({
        "event_id": event_id,
        "source_filename": video_prov.source_filename,
        "source_relpath": video_prov.source_relpath,
        "source_creation_time": video_prov.source_creation_time,
        "source_creation_time_utc": video_prov.source_creation_time_utc,
        "source_creation_timezone": video_prov.source_creation_timezone,
        "source_creation_source": video_prov.source_creation_source,
        "source_creation_time_exif": _iso_to_exif_datetime(video_prov.source_creation_time),
        "source_video_sha256": video_prov.source_video_sha256,
        "detection_timestamp": format_video_offset(detection_timestamp_sec),
        "detection_timestamp_sec": round(float(detection_timestamp_sec), 2),
        "processing_timestamp": proc_iso,
        "processing_timestamp_exif": proc_exif,
        "detection_class": str(detection_class),
        "track_id": int(track_id),
        "confidence": round(float(confidence), 4),
        "snapshot_dimensions": f"{snap_w}x{snap_h}",
    })
    return record


# ---------------------------------------------------------------------------
# Primary export pipeline (zero-recompression)
# ---------------------------------------------------------------------------

def export_forensic_snapshot(
    snapshot_dir: str,
    filename: str,
    crop_bgr: np.ndarray,
    provenance: Mapping[str, Any],
    config: ForensicConfig,
    subject_box_in_crop: tuple[int, int, int, int] | None = None,
    logger: Any = None,
) -> tuple[bool, str, dict[str, Any]]:
    """
    Watermark (if enabled) -> encode once -> losslessly inject EXIF+XMP ->
    atomically commit -> SHA-256 the exact final bytes.
    """
    final_path = os.path.join(snapshot_dir, filename)
    temp_path = final_path + f".{os.getpid()}.tmp.jpg"
    updated_meta = dict(provenance)

    # Merge user-supplied origin (site/operator/location) into meta so XMP
    # tags <bipod:Origin*> are populated.
    origin = getattr(config, "origin", None) or {}
    if isinstance(origin, Mapping):
        for key in ("site", "operator", "location"):
            val = origin.get(key)
            if isinstance(val, str) and val.strip():
                updated_meta[f"origin_{key}"] = val.strip()

    def _warn(msg: str) -> None:
        if logger is not None:
            logger(msg)

    try:
        render_img = crop_bgr
        if config.watermark_enabled:
            try:
                render_img = apply_forensic_watermark(
                    crop_bgr, updated_meta, config, subject_box=subject_box_in_crop
                )
            except Exception as wm_exc:
                _warn(f"[FORENSIC] Watermark failed for {filename}: {wm_exc}")
                render_img = crop_bgr

        ok, encoded = cv2.imencode(
            ".jpg", render_img, [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality]
        )
        if not ok or encoded is None or encoded.size == 0:
            return False, "", updated_meta

        jpeg_bytes = encoded.tobytes()

        if config.jpeg_metadata_enabled:
            try:
                jpeg_bytes = inject_jpeg_metadata_bytes(jpeg_bytes, updated_meta)
            except Exception as meta_exc:
                _warn(f"[FORENSIC] JPEG metadata embedding failed for {filename}: {meta_exc}")

        with open(temp_path, "wb") as f:
            f.write(jpeg_bytes)
            f.flush()
            os.fsync(f.fileno())

        if not os.path.isfile(temp_path) or os.path.getsize(temp_path) == 0:
            return False, "", updated_meta

        os.replace(temp_path, final_path)

        snap_sha256 = ""
        if config.snapshot_hash_enabled:
            try:
                snap_sha256 = compute_file_sha256(final_path)
            except Exception as hash_exc:
                _warn(f"[FORENSIC] SHA-256 hashing failed for {filename}: {hash_exc}")
                snap_sha256 = ""

        updated_meta["snapshot_sha256"] = snap_sha256
        return True, snap_sha256, updated_meta

    except Exception as exc:
        _warn(f"[FORENSIC] Snapshot export failed for {filename}: {exc}")
        return False, "", updated_meta
    finally:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Legacy pipeline wrapper (forensics.py signature)
# ---------------------------------------------------------------------------

def process_snapshot_with_forensics(
    image: np.ndarray,
    snapshot_dir: str,
    video_rel: str,
    video_path: Optional[str] = None,
    primary_class: str = "",
    track_id: int = 0,
    confidence: float = 0.0,
    timestamp: float = 0.0,
    video_duration: Optional[float] = None,
    event_id: Optional[str] = None,
    config: Optional[ForensicConfig] = None,
    backend: str = "",
    model: str = "",
    precision: str = "",
    model_input_size: Optional[Tuple[int, int]] = None,
    video_sha256: Optional[str] = None,
) -> Tuple[bool, str, Optional[str]]:
    """
    Backward-compatible wrapper. Returns (success, snapshot_path_or_hash, hash).

    NOTE: Return signature preserved as (ok, message, hash) — 'message' on
    success is the snapshot hash for legacy compatibility; on failure it is
    an error string. Prefer export_forensic_snapshot() for new code.
    """
    if config is None:
        config = ForensicConfig()

    snapshot_name = f"{uuid.uuid4().hex[:8]}_{track_id}.jpg"

    proc_ctx = {
        "software": BIPOD_SOFTWARE_NAME,
        "brand": BIPOD_BRAND_NAME,
        "software_version": BIPOD_VIDEO_VERSION,
        "backend": backend or "unknown",
        "device": "AUTO",
        "model": model or "unknown",
        "precision": precision or "unknown",
        "model_input_size": (
            f"{model_input_size[0]}x{model_input_size[1]}" if model_input_size else "unknown"
        ),
    }
    now_local = datetime.now().astimezone()
    meta: dict[str, Any] = dict(proc_ctx)
    meta.update({
        "event_id": event_id or generate_event_id(video_rel, track_id, timestamp),
        "source_filename": os.path.basename(video_path) if video_path else video_rel,
        "source_relpath": video_rel,
        "source_creation_time": "unknown",
        "source_creation_time_utc": "unknown",
        "source_creation_timezone": "unknown",
        "source_creation_source": "unknown",
        "source_video_sha256": video_sha256 or "",
        "detection_timestamp": format_video_offset(timestamp),
        "detection_timestamp_sec": round(float(timestamp), 2),
        "processing_timestamp": now_local.isoformat(timespec="seconds"),
        "processing_timestamp_exif": now_local.strftime("%Y:%m:%d %H:%M:%S"),
        "processing_timezone": meta.get("processing_timezone", "unknown"),
        "detection_class": primary_class or "unknown",
        "track_id": int(track_id),
        "confidence": round(float(confidence), 4),
        "snapshot_dimensions": f"{image.shape[1]}x{image.shape[0]}",
    })
    if video_duration is not None:
        meta["video_duration_sec"] = float(video_duration)

    ok, snap_sha, _ = export_forensic_snapshot(
        snapshot_dir=snapshot_dir,
        filename=snapshot_name,
        crop_bgr=image,
        provenance=meta,
        config=config,
    )
    if not ok:
        return False, f"Failed to export snapshot: {snapshot_name}", None
    return True, snap_sha or snapshot_name, snap_sha


# ---------------------------------------------------------------------------
# CLI integration
# ---------------------------------------------------------------------------

def add_forensic_args(parser: Any) -> None:
    parser.add_argument(
        "--forensic-watermark-disabled",
        action="store_true", dest="forensic_watermark_disabled",
        help="Disable visible forensic watermark on snapshots",
    )
    parser.add_argument(
        "--forensic-watermark-position",
        choices=["bottom_left", "bottom_right", "top_left", "top_right", "center"],
        default="bottom_left",
        help="Watermark position on snapshots",
    )
    parser.add_argument(
        "--forensic-watermark-compact",
        choices=["auto", "small", "large"],
        default="auto",
        help="Watermark size scaling mode",
    )
    parser.add_argument(
        "--forensic-metadata-disabled",
        action="store_true", dest="forensic_metadata_disabled",
        help="(Deprecated) Metadata is unconditionally embedded per forensic policy",
    )
    parser.add_argument(
        "--forensic-sha256-snapshot",
        action="store_true", default=True,
        help="Enable SHA-256 hashing of exported snapshots",
    )
    parser.add_argument(
        "--forensic-sha256-source",
        action="store_true", default=False,
        help="Enable SHA-256 hashing of source video files (slow for large videos)",
    )
    parser.add_argument(
        "--forensic-watermark-transparency",
        type=float, default=0.72,
        help="Watermark background transparency (0.0-1.0)",
    )
    parser.add_argument(
        "--forensic-watermark-font-size-scale",
        type=float, default=0.0,
        help="Watermark font size scaling factor (0.0 = auto)",
    )


# ---------------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------------

__all__ = [
    # Constants
    "BIPOD_SOFTWARE_NAME", "BIPOD_BRAND_NAME", "BIPOD_VIDEO_VERSION",
    "XMP_NAMESPACE_URI", "DEFAULT_CONFIG_FILENAME",
    # Config
    "ForensicConfig", "load_bipod_config", "resolve_config_path",
    "extract_model_settings_from_config",
    # Processor context
    "collect_processor_context", "introspect_detector_metadata",
    # Video provenance
    "VideoProvenance", "build_video_provenance",
    "extract_video_creation_timestamp", "parse_timestamp_string",
    "compute_file_sha256", "compute_sha256", "compute_sha256_file",
    "format_video_offset",
    # Watermark
    "apply_forensic_watermark",
    # JPEG injection
    "inject_jpeg_metadata_bytes",
    # Provenance / export
    "build_snapshot_provenance",
    "export_forensic_snapshot",
    "process_snapshot_with_forensics",
    # Event IDs
    "make_event_id", "generate_event_id",
    # CLI
    "add_forensic_args",
      # Extraction / verification
    "extract_jpeg_metadata_bytes",
    "verify_jpeg_snapshot",
]
