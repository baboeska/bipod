#!/usr/bin/env python3
"""
Bipod Forensic Provenance Module (Unified + MP4 Chain + ESP32 Capture Provenance)

Zero-recompression forensic provenance for exported Bipod JPEG snapshots and
tamper-evident sidecar manifests/ledgers for recorded MP4 videos, while
preserving full backward compatibility with existing Bipod tools.

Adds ESP32-side capture provenance: the firmware writes a standards-
compliant APP1 XMP segment under the `bipod-capture` namespace carrying
device MAC, boot count, clock source, tamper state, and a hardware SHA-256
of the JPEG bytes as committed to SD. That segment survives the detection
pipeline's APP1 re-stamping (see _strip_bipod_app1_segments) so both layers
of provenance coexist in the exported file.

Public entry points:
  - load_bipod_config() / ForensicConfig.from_dict() / .from_args()
  - collect_processor_context() / introspect_detector_metadata()
  - build_video_provenance() / compute_file_sha256()
  - apply_forensic_watermark()
  - inject_jpeg_metadata_bytes()  (lossless, direct JPEG byte injection)
  - extract_jpeg_metadata_bytes() / verify_jpeg_snapshot()
  - extract_capture_provenance()  (ESP32 capture block reader)
  - export_forensic_snapshot()   (recommended primary JPEG pipeline)
  - process_snapshot_with_forensics()  (backward-compat JPEG wrapper)
  - resolve_signing_secret() / sign_manifest_hmac()
  - sample_video_frame_hashes() / collect_clock_sync_info()
  - build_video_manifest() / export_video_forensics()
  - append_forensic_ledger() / process_video_with_forensics()
  - verify_video_evidence()
  - make_event_id() / generate_event_id()
  - add_forensic_args()  (CLI integration)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import getpass
import hashlib
import hmac
import json
import os
from pathlib import Path
import platform
import html
import re
import socket
import struct
import subprocess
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
DEFAULT_CONFIG_FILENAME = "config.yaml"
FORENSIC_MANIFEST_VERSION = "1.0"

# ESP32 capture-provenance namespace. Distinct from XMP_NAMESPACE_URI so
# the two blocks never collide on tag names. See extract_capture_provenance.
CAPTURE_NAMESPACE_URI = "https://github.com/baboeska/bipod-ov/ns/capture/1.0/"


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
    # opacity: 1.0 = solid box, 0.0 = box not printed (text-only watermark).
    # Public key retained as `watermark_transparency` for config compatibility.
    watermark_transparency: float = 0.85
    watermark_font_size_scale: float = 0.0   # 0.0 = auto (use bipod_forensic heuristics)

    # Optional MP4 forensic chain settings (all default-safe)
    videos_enabled: bool = True
    write_sidecar: bool = True
    embed_container_metadata: bool = True
    sample_frame_hashes: bool = True
    frame_sample_count: int = 8
    best_track_snapshots_enabled: bool = False
    best_track_snapshot_mode: str = "crop"     # "crop" or "full_frame"
    best_track_crop_padding: float = 0.15
    best_track_min_confidence: float = 0.0
    ledger_enabled: bool = True
    ledger_filename: str = "forensic-ledger.jsonl"
    hmac_key_env: str = "BIPOD_FORENSIC_HMAC_KEY"
    hmac_key: Optional[str] = None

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
            transparency = float(forensic.get("watermark_transparency", 0.85))
        except (TypeError, ValueError):
            transparency = 0.85
        # 1.0 = solid box, 0.0 = box not printed (text-only watermark).
        transparency = max(0.0, min(1.0, transparency))

        try:
            font_scale = float(forensic.get("watermark_font_size_scale", 0.0))
        except (TypeError, ValueError):
            font_scale = 0.0

        origin_raw = forensic.get("origin")
        origin_dict: dict = dict(origin_raw) if isinstance(origin_raw, Mapping) else {}

        snap_hash = bool(
            sha.get(
                "snapshot_hash_enabled",
                sha.get("sha256_snapshot_enabled", forensic.get("sha256_snapshot_enabled", True)),
            )
        )
        src_hash = bool(
            sha.get(
                "source_video_hash_enabled",
                sha.get("sha256_source_enabled", forensic.get("sha256_source_enabled", False)),
            )
        )

        try:
            sample_count = max(1, min(128, int(forensic.get("frame_sample_count", 8))))
        except (TypeError, ValueError):
            sample_count = 8

        hmac_env = str(forensic.get("hmac_key_env", "BIPOD_FORENSIC_HMAC_KEY")).strip() or "BIPOD_FORENSIC_HMAC_KEY"
        hmac_raw = forensic.get("hmac_key")
        hmac_val = str(hmac_raw).strip() if hmac_raw is not None and str(hmac_raw).strip() else None

        return cls(
            origin=origin_dict,
            watermark_enabled=bool(forensic.get("watermark_enabled", True)),
            watermark_position=pos,
            watermark_compact=compact,
            snapshot_hash_enabled=snap_hash,
            source_video_hash_enabled=src_hash,
            jpeg_quality=max(50, min(100, int(forensic.get("jpeg_quality", 92)))),
            jpeg_metadata_enabled=True,
            processor_metadata_enabled=True,
            watermark_transparency=transparency,
            watermark_font_size_scale=max(0.0, font_scale),
            videos_enabled=bool(forensic.get("videos_enabled", True)),
            write_sidecar=bool(forensic.get("write_sidecar", True)),
            embed_container_metadata=bool(forensic.get("embed_container_metadata", True)),
            sample_frame_hashes=bool(forensic.get("sample_frame_hashes", True)),
            frame_sample_count=sample_count,
            ledger_enabled=bool(forensic.get("ledger_enabled", True)),
            ledger_filename=str(forensic.get("ledger_filename", "forensic-ledger.jsonl")).strip()
            or "forensic-ledger.jsonl",
            best_track_snapshots_enabled=bool(forensic.get("best_track_snapshots_enabled", False)),
            best_track_snapshot_mode=(
                str(forensic.get("best_track_snapshot_mode", "crop")).strip().lower()
                if str(forensic.get("best_track_snapshot_mode", "crop")).strip().lower() in {"crop", "full_frame"}
                else "crop"
            ),
            best_track_crop_padding=max(0.0, float(forensic.get("best_track_crop_padding", 0.15) or 0.0)),
            best_track_min_confidence=max(
                0.0, min(1.0, float(forensic.get("best_track_min_confidence", 0.0) or 0.0))
            ),
            hmac_key_env=hmac_env,
            hmac_key=hmac_val,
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
                getattr(args, "forensic_watermark_transparency", 0.85)
            )
        except (TypeError, ValueError):
            pass
        try:
            cfg.watermark_font_size_scale = float(
                getattr(args, "forensic_watermark_font_size_scale", 0.0)
            )
        except (TypeError, ValueError):
            pass
        if getattr(args, "forensic_hmac_key_env", None):
            cfg.hmac_key_env = str(args.forensic_hmac_key_env).strip()
        if getattr(args, "forensic_no_frame_hashes", False):
            cfg.sample_frame_hashes = False
        cfg.best_track_snapshots_enabled = bool(
            getattr(args, "forensic_best_track_snapshots", False)
        )
        snap_mode = str(getattr(args, "forensic_best_track_snapshot_mode", "crop")).strip().lower()
        cfg.best_track_snapshot_mode = snap_mode if snap_mode in {"crop", "full_frame"} else "crop"
        try:
            cfg.best_track_crop_padding = max(0.0, float(getattr(args, "forensic_best_track_crop_padding", 0.15)))
        except (TypeError, ValueError):
            pass
        try:
            cfg.best_track_min_confidence = max(0.0, min(1.0, float(getattr(args, "forensic_best_track_min_confidence", 0.0))))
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
        r"[T _-](?P<H>[0-2]\d)[:_-]?(?P<M>[0-5]\d)[:_-]?(?P<S>[0-5]\d)(?!\d)"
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
    # box_opacity: 1.0 = solid box, 0.0 = box not printed (text-only).
    box_opacity = max(0.0, min(1.0, config.watermark_transparency))
    if box_opacity > 0.0:
        cv2.addWeighted(dark, box_opacity, roi, 1.0 - box_opacity, 0.0, dst=roi)
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (80, 210, 255), 1, lineType=cv2.LINE_AA)
    # Text is always drawn at full opacity so it remains readable at any box opacity.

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
        ("OriginSite", meta.get("origin_site", "")),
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


def _iter_jpeg_segments(jpeg_bytes: bytes):
    """Yield (marker, seg_start, seg_end, payload) for each marker before SOS/EOI."""
    if len(jpeg_bytes) < 4 or jpeg_bytes[:2] != b"\xff\xd8":
        return
    pos = 2
    n = len(jpeg_bytes)
    while pos + 2 <= n:
        if jpeg_bytes[pos] != 0xFF:
            return
        # Skip any 0xFF fill bytes before the marker code
        while pos + 1 < n and jpeg_bytes[pos + 1] == 0xFF:
            pos += 1
        if pos + 2 > n:
            return
        marker = jpeg_bytes[pos + 1]
        if marker == 0x00:
            pos += 2
            continue
        if marker in (0xD8, 0xD9) or marker == 0x01 or 0xD0 <= marker <= 0xD7:
            pos += 2
            continue
        if marker == 0xDA or pos + 4 > n:
            return
        seg_len = struct.unpack(">H", jpeg_bytes[pos + 2:pos + 4])[0]
        seg_start = pos + 4
        seg_end = seg_start + seg_len - 2
        if seg_len < 2 or seg_end > n:
            return
        yield marker, pos, seg_end, jpeg_bytes[seg_start:seg_end]
        pos = seg_end


def _strip_bipod_app1_segments(jpeg_bytes: bytes) -> tuple[bytes, int]:
    """Remove existing EXIF/XMP APP1 segments so fresh metadata is authoritative."""
    out = bytearray(jpeg_bytes[:2])
    pos = 2
    removed = 0
    for marker, marker_pos, seg_end, payload in _iter_jpeg_segments(jpeg_bytes):
        out.extend(jpeg_bytes[pos:marker_pos])
        pos = seg_end
        if marker == 0xE1 and (payload.startswith(EXIF_HEADER) or payload.startswith(XMP_HEADER)):
            # Preserve the ESP32's capture-provenance block: it uses the
            # same APP1 XMP header as the detection pipeline but a
            # distinct XML namespace (bipod-capture). Stripping it would
            # destroy the on-device integrity guarantee.
            if b"<bipod-capture:" in payload:
                out.extend(jpeg_bytes[marker_pos:seg_end])
                continue
            removed += 1
            continue
        out.extend(jpeg_bytes[marker_pos:seg_end])
    out.extend(jpeg_bytes[pos:])
    return bytes(out), removed


def inject_jpeg_metadata_bytes(jpeg_bytes: bytes, meta: Mapping[str, Any]) -> bytes:
    if len(jpeg_bytes) < 4 or jpeg_bytes[:2] != b"\xff\xd8":
        raise ValueError("Invalid JPEG bitstream: missing SOI marker")

    # Remove any pre-existing EXIF/XMP APP1 segments so the new metadata
    # is authoritative (no duplicate-segment shadowing).
    stripped, _removed = _strip_bipod_app1_segments(jpeg_bytes)

    exif_seg = _build_exif_app1_segment(meta)
    xmp_seg = _build_xmp_app1_segment(meta)

    insert_pos = 2
    if len(stripped) >= 6 and stripped[2:4] == b"\xff\xe0":
        seg_len = struct.unpack(">H", stripped[4:6])[0]
        if 2 + 2 + seg_len <= len(stripped):
            insert_pos = 2 + 2 + seg_len
    return stripped[:insert_pos] + exif_seg + xmp_seg + stripped[insert_pos:]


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
                # Skip the capture-provenance block, which is XMP but uses
                # a different namespace; it is read by extract_capture_provenance.
                if b"<bipod-capture:" not in payload:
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
                result[tag] = html.unescape(m.group(1))

    # --- EXIF UserComment JSON -------------------------------------------
    if exif_payload:
        try:
            idx = exif_payload.find(b"ASCII\x00\x00\x00")
            if idx >= 0:
                json_start = exif_payload.find(b"{", idx)
                if json_start >= 0:
                    candidate = exif_payload[json_start:].split(b"\x00")[0]
                    result["UserCommentJSON"] = json.loads(
                        candidate.decode("ascii", errors="replace")
                    )
        except Exception:
            pass

    return result


# ---------------------------------------------------------------------------
# ESP32 capture-provenance extraction
# ---------------------------------------------------------------------------

CAPTURE_NS_PREFIX = "bipod-capture:"

_CAPTURE_TAGS = (
    "CaptureTimestamp", "CaptureSHA256", "ClockSource",
    "ClockEpochAtSync", "RebootsSinceSync", "DeviceMAC", "Board",
    "FirmwareVersion", "BootCount", "BootFolderId", "SnapshotSequence",
    "LastBootReason", "TamperState", "SDCardTotalMB", "SDCardFreeMB",
)


def extract_capture_provenance(jpeg_bytes: bytes) -> dict[str, str]:
    """
    Extract the ESP32's <bipod-capture:...> XMP block from a JPEG.

    The capture block is written by the ESP32 firmware into a
    standards-compliant APP1 XMP segment using the bipod-capture
    namespace. It survives bipod_forensic.py's detection-metadata
    re-stamping (see _strip_bipod_app1_segments) and is therefore
    present on the exported file.

    Returns a dict keyed by tag name (without the prefix), or {} if the
    block is absent or malformed. Never raises.
    """
    out: dict[str, str] = {}
    if not jpeg_bytes or len(jpeg_bytes) < 4 or jpeg_bytes[:2] != b"\xff\xd8":
        return out

    pos, n = 2, len(jpeg_bytes)
    while pos + 4 <= n:
        if jpeg_bytes[pos] != 0xFF:
            break
        marker = jpeg_bytes[pos + 1]
        if marker in (0xD8, 0xD9):
            pos += 2
            continue
        if marker == 0xDA:
            break
        seg_len = struct.unpack(">H", jpeg_bytes[pos + 2:pos + 4])[0]
        seg_start = pos + 4
        seg_end = seg_start + seg_len - 2
        if seg_len < 2 or seg_end > n:
            break
        payload = jpeg_bytes[seg_start:seg_end]
        if marker == 0xE1 and payload.startswith(XMP_HEADER):
            text = payload[len(XMP_HEADER):].decode("utf-8", errors="replace")
            if CAPTURE_NS_PREFIX in text:
                for tag in _CAPTURE_TAGS:
                    m = re.search(
                        rf"<bipod-capture:{tag}>(.*?)</bipod-capture:{tag}>",
                        text, re.DOTALL,
                    )
                    if m:
                        out[tag] = m.group(1)
                if out:
                    return out
        pos = seg_end
    return out


def verify_jpeg_snapshot(
    file_path: str,
    expected_sha256: Optional[str] = None,
    *,
    require_capture: bool = False,
) -> tuple[bool, str]:
    """
    Verify an exported Bipod JPEG snapshot.
    Returns (ok, message). Message is a single line, human readable.

    If require_capture=True, fails when the ESP32 capture-provenance block
    is absent, or when the snapshot was taken in stolen/tamper mode.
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

    if expected_sha256:
        exp = expected_sha256.strip().lower()
        if exp and exp != actual_sha:
            return False, (
                f"sha256 mismatch vs ledger: "
                f"expected {exp[:16]}… got {actual_sha[:16]}…"
            )

    embedded = str(meta.get("SnapshotSHA256") or "").strip()
    if embedded and embedded.lower() != actual_sha:
        return False, (
            f"embedded SnapshotSHA256 mismatch: "
            f"XMP says {embedded[:16]}…, file is {actual_sha[:16]}…"
        )

    # ---- ESP32 capture-provenance block -------------------------------
    cap = extract_capture_provenance(data)
    if require_capture and not cap:
        return False, "no ESP32 capture-provenance block (bipod-capture) found"

    if cap:
        # Tamper state is always fatal if the snapshot was taken in stolen mode.
        if (cap.get("TamperState") or "").strip().lower() == "stolen":
            return False, (
                f"snapshot was captured in TAMPER/STOLEN mode "
                f"(MAC={cap.get('DeviceMAC', '?')}, "
                f"boot={cap.get('BootCount', '?')})"
            )

        declared_cap_sha = (cap.get("CaptureSHA256") or "").strip().lower()
        if declared_cap_sha and declared_cap_sha != "unavailable":
            # The capture block hashes the JPEG as written by the ESP32.
            # If bipod_forensic.py re-stamped the file with detection
            # metadata (which it does), the on-disk bytes will no longer
            # match this hash — and that is expected. A mismatch is
            # informational, not fatal. The ledger's post-injection
            # SnapshotSHA256 covers the final bytes.
            if declared_cap_sha != actual_sha:
                cap_status = (
                    f"capture-hash-differs (expected for re-stamped files; "
                    f"ESP32={declared_cap_sha[:16]}…, disk={actual_sha[:16]}…)"
                )
            else:
                cap_status = "capture-hash-matches"
        else:
            cap_status = "capture-hash-unavailable"
    else:
        cap_status = "no-capture-block"

    # Cross-check XMP vs EXIF UserCommentJSON so editing only one side is
    # detected.
    user_json = meta.get("UserCommentJSON")
    if isinstance(user_json, Mapping):
        field_map = (
            ("EventID", "event_id"),
            ("DetectionClass", "detection_class"),
            ("TrackID", "track_id"),
            ("Confidence", "confidence"),
            ("SourceFilename", "source_filename"),
            ("DetectionTimestamp", "detection_timestamp"),
        )
        for xmp_key, json_key in field_map:
            xmp_val = str(meta.get(xmp_key, "")).strip()
            json_val = user_json.get(json_key)
            if json_val is None:
                continue
            json_str = str(json_val).strip()
            if xmp_val and json_str and xmp_val != json_str:
                if xmp_key == "Confidence":
                    try:
                        if abs(float(xmp_val) - float(json_str)) < 1e-4:
                            continue
                    except ValueError:
                        pass
                return False, (
                    f"XMP/EXIF mismatch on {xmp_key}: "
                    f"XMP={xmp_val!r} EXIF={json_str!r}"
                )

    id_bits = []
    for k in ("ProcessorHostname", "ProcessorUsername", "ProcessorSystem"):
        v = str(meta.get(k) or "").strip()
        if v:
            id_bits.append(f"{k}={v}")
    for k in ("OriginSite", "OriginOperator", "OriginLocation"):
        v = str(meta.get(k) or "").strip()
        if v:
            id_bits.append(f"{k}={v}")
    if cap:
        for k in ("DeviceMAC", "Board", "FirmwareVersion", "ClockSource"):
            v = (cap.get(k) or "").strip()
            if v:
                id_bits.append(f"{k}={v}")
    id_summary = ", ".join(id_bits) if id_bits else "no identity tags"

    return True, (
        f"OK (sha256={actual_sha[:16]}…; {id_summary}; {cap_status})"
    )


# ---------------------------------------------------------------------------
# MP4 Forensic Provenance, Frame Sampling, Clock Sync & Chained Ledger
# ---------------------------------------------------------------------------

def resolve_signing_secret(
    explicit_secret: Optional[str] = None,
    env_var: str = "BIPOD_FORENSIC_HMAC_KEY",
) -> Optional[str]:
    """Resolve an HMAC signing secret from an explicit value or environment variable."""
    if explicit_secret is not None and str(explicit_secret).strip():
        return str(explicit_secret).strip()
    env_name = str(env_var or "BIPOD_FORENSIC_HMAC_KEY").strip() or "BIPOD_FORENSIC_HMAC_KEY"
    env_val = os.environ.get(env_name, "").strip()
    return env_val or None


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sign_manifest_hmac(manifest: Mapping[str, Any], secret: str) -> str:
    """Compute a deterministic HMAC-SHA256 over a manifest without its signature field."""
    # Cover every key except hmac_sha256 itself, including hmac_signed
    # and hmac_key_id, so those cannot be tampered with silently.
    unsigned = {k: v for k, v in manifest.items() if k != "hmac_sha256"}
    mac = hmac.new(secret.encode("utf-8"), _canonical_json_bytes(unsigned), hashlib.sha256)
    return mac.hexdigest()


_SUPPORTED_EMBED_EXTS = {".mp4", ".m4v", ".mov"}


def embed_mp4_tags(video_path: str, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """
    Best-effort embed of forensic tags into an ISO-BMFF container (MP4/MOV/M4V).

    MUST be called BEFORE build_video_manifest() so artifact.sha256 covers the
    final bytes. Rewrites the `moov` atom in place; not safe on files still
    held open by a decoder or writer.

    Returns:
        {"ok": bool, "reason": str, "atoms": [str], "pre_embed_sha256": str}

    ok=False is non-fatal: the sidecar + ledger still carry the full chain.
    `mutagen` is imported lazily because bipod-live.py loads this module by path.
    """
    p = Path(video_path)
    ext = p.suffix.lower()
    if ext not in _SUPPORTED_EMBED_EXTS:
        return {
            "ok": False,
            "reason": f"unsupported_container:{ext.lstrip('.')}",
            "atoms": [],
            "pre_embed_sha256": "",
        }

    try:
        from mutagen.mp4 import MP4  # lazy
    except ImportError:
        return {"ok": False, "reason": "mutagen_unavailable", "atoms": [], "pre_embed_sha256": ""}

    try:
        pre_sha = compute_file_sha256(str(p))
    except OSError as exc:
        return {"ok": False, "reason": f"pre_hash_failed:{exc}", "atoms": [], "pre_embed_sha256": ""}

    origin = manifest.get("origin") if isinstance(manifest.get("origin"), Mapping) else {}
    event_id = str(manifest.get("event_id", ""))
    software_version = str(manifest.get("software_version", BIPOD_VIDEO_VERSION))
    atoms: list[str] = []

    try:
        mp4 = MP4(str(p))
        mp4["\xa9cmt"] = [event_id]
        atoms.append("\xa9cmt")
        mp4["\xa9too"] = [software_version]
        atoms.append("\xa9too")

        freeform_sha = "----:com.apple.iTunes:BIPOD_SHA256"
        mp4[freeform_sha] = [pre_sha.encode("utf-8")]
        atoms.append(freeform_sha)

        freeform_evt = "----:com.apple.iTunes:BIPOD_EVENT"
        mp4[freeform_evt] = [event_id.encode("utf-8")]
        atoms.append(freeform_evt)

        site = str(origin.get("site", "") or "")
        op = str(origin.get("operator", "") or "")
        loc = str(origin.get("location", "") or "")
        if site or op or loc:
            freeform_origin = "----:com.apple.iTunes:BIPOD_ORIGIN"
            mp4[freeform_origin] = [
                f"site={site};operator={op};location={loc}".encode("utf-8")
            ]
            atoms.append(freeform_origin)

        # mutagen.save() rewrites moov internally with a sibling tempfile +
        # os.replace. To keep the forensic guarantee we fsync the parent dir
        # afterwards so the rename is durable across a crash.
        mp4.save()
        try:
            dir_fd = os.open(str(p.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass  # fsync of dir unsupported on some FS; non-fatal
        return {"ok": True, "reason": "", "atoms": atoms, "pre_embed_sha256": pre_sha}
    except Exception as exc:
        return {
            "ok": False,
            "reason": f"embed_failed:{type(exc).__name__}:{exc}",
            "atoms": [],
            "pre_embed_sha256": pre_sha,
        }


def collect_clock_sync_info() -> dict[str, Any]:
    """Collect local/UTC timestamps and best-effort OS time-sync state for court context."""
    now_local = datetime.now().astimezone()
    now_utc = datetime.now(timezone.utc)
    tz_offset = now_local.strftime("%z")
    if tz_offset and len(tz_offset) == 5:
        tz_offset = f"{tz_offset[:3]}:{tz_offset[3:]}"

    ntp_status = "unknown"
    clock_synced: Optional[bool] = None

    if platform.system().lower() == "linux":
        try:
            res = subprocess.run(
                ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            val = res.stdout.strip().lower()
            if val in {"yes", "true", "1"}:
                ntp_status = "timedatectl:synchronized"
                clock_synced = True
            elif val in {"no", "false", "0"}:
                ntp_status = "timedatectl:unsynchronized"
                clock_synced = False
        except Exception:
            pass

        if ntp_status == "unknown":
            for adj_path in ("/etc/adjtime", "/var/lib/chrony/chrony.drift"):
                if os.path.exists(adj_path):
                    ntp_status = f"present:{Path(adj_path).name}"
                    break

    return {
        "local_iso": now_local.isoformat(timespec="seconds"),
        "utc_iso": now_utc.isoformat(timespec="seconds"),
        "timezone_name": now_local.tzname() or "unknown",
        "timezone_offset": tz_offset or "unknown",
        "clock_synchronized": clock_synced,
        "ntp_status": ntp_status,
    }


def sample_video_frame_hashes(
    video_path: str,
    sample_count: int = 8,
) -> dict[str, Any]:
    """
    Sample evenly spaced frames across a video (always including first and last
    readable frames when available) and compute SHA-256 over raw BGR bytes.
    """
    target_samples = max(1, min(128, int(sample_count)))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "ok": False,
            "error": "unable_to_open_video",
            "frame_count": 0,
            "fps": 0.0,
            "width": 0,
            "height": 0,
            "duration_sec": 0.0,
            "samples": [],
        }

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        samples: list[dict[str, Any]] = []
        if total_frames > 0:
            if total_frames <= target_samples:
                indices = list(range(total_frames))
            else:
                raw_idx = np.linspace(0, total_frames - 1, num=target_samples, dtype=int)
                indices = sorted({int(i) for i in raw_idx})
                if indices[0] != 0:
                    indices = [0] + indices
                if indices[-1] != total_frames - 1:
                    indices = indices + [total_frames - 1]

            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    continue
                if width == 0 or height == 0:
                    height, width = frame.shape[:2]
                frame_sha = hashlib.sha256(frame.tobytes()).hexdigest()
                offset_sec = round(idx / fps, 3) if fps > 0 else None
                samples.append({
                    "frame_index": int(idx),
                    "offset_sec": offset_sec,
                    "shape": [int(frame.shape[1]), int(frame.shape[0]), int(frame.shape[2] if frame.ndim == 3 else 1)],
                    "bgr_sha256": frame_sha,
                })
        else:
            idx = 0
            while len(samples) < target_samples:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    break
                if width == 0 or height == 0:
                    height, width = frame.shape[:2]
                frame_sha = hashlib.sha256(frame.tobytes()).hexdigest()
                offset_sec = round(idx / fps, 3) if fps > 0 else None
                samples.append({
                    "frame_index": int(idx),
                    "offset_sec": offset_sec,
                    "shape": [int(frame.shape[1]), int(frame.shape[0]), int(frame.shape[2] if frame.ndim == 3 else 1)],
                    "bgr_sha256": frame_sha,
                })
                idx += 1

        duration_sec = round(total_frames / fps, 3) if (fps > 0 and total_frames > 0) else None
        return {
            "ok": True,
            "frame_count": total_frames,
            "fps": round(fps, 3) if fps > 0 else 0.0,
            "width": width,
            "height": height,
            "duration_sec": duration_sec,
            "samples": samples,
        }
    finally:
        cap.release()


def build_video_manifest(
    video_path: str,
    *,
    event_id: Optional[str] = None,
    camera: str = "",
    primary_class: str = "",
    track_id: int = 0,
    confidence: float = 0.0,
    started_iso: Optional[str] = None,
    ended_iso: Optional[str] = None,
    duration_sec: Optional[float] = None,
    origin: Optional[Mapping[str, Any]] = None,
    processor_ctx: Optional[Mapping[str, Any]] = None,
    sample_frames: bool = True,
    sample_count: int = 8,
    signing_secret: Optional[str] = None,
    key_id: Optional[str] = None,
    container_embedding: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a court-ready forensic provenance manifest for a video file."""
    p = Path(video_path).resolve()
    st = p.stat()
    video_sha256 = compute_file_sha256(str(p))
    clock_info = collect_clock_sync_info()
    proc_info = dict(processor_ctx) if processor_ctx else collect_processor_context(
        backend_name="unknown",
        model_path="unknown",
    )

    frame_info = (
        sample_video_frame_hashes(str(p), sample_count=sample_count)
        if sample_frames
        else {
            "ok": True,
            "skipped": True,
            "frame_count": 0,
            "fps": 0.0,
            "width": 0,
            "height": 0,
            "duration_sec": duration_sec,
            "samples": [],
        }
    )

    orig_dict = dict(origin) if isinstance(origin, Mapping) else {}
    resolved_event_id = event_id or make_event_id(p.stem, int(track_id or 0), primary_class or "event")
    effective_duration = duration_sec if duration_sec is not None else frame_info.get("duration_sec")

    manifest: dict[str, Any] = {
        "schema_version": FORENSIC_MANIFEST_VERSION,
        "software": proc_info.get("software", BIPOD_SOFTWARE_NAME),
        "software_version": proc_info.get("software_version", BIPOD_VIDEO_VERSION),
        "event_id": resolved_event_id,
        "artifact": {
            "filename": p.name,
            "path": str(p),
            "size_bytes": int(st.st_size),
            "sha256": video_sha256,
            "file_mtime_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds"),
        },
        "recording_window": {
            "started": started_iso or "",
            "ended": ended_iso or clock_info["local_iso"],
            "duration_sec": effective_duration,
        },
        "detection_summary": {
            "camera": camera or str(orig_dict.get("camera", "")),
            "primary_class": primary_class or "",
            "track_id": int(track_id or 0),
            "confidence": round(float(confidence or 0.0), 4),
        },
        "origin": orig_dict,
        "clock": clock_info,
        "processor": proc_info,
        "media_inspection": frame_info,
    }
    if container_embedding is not None:
        # Post-embed hash is artifact.sha256 (computed above); the pre-embed
        # hash lets an auditor prove this file was derived from a known input.
        artifact = manifest.get("artifact") if isinstance(manifest.get("artifact"), dict) else {}
        if isinstance(container_embedding.get("pre_embed_sha256"), str) and container_embedding.get("pre_embed_sha256"):
            artifact["sha256_pre_embed"] = str(container_embedding["pre_embed_sha256"])
            manifest["artifact"] = artifact
        manifest["container_embedding"] = {
            "ok": bool(container_embedding.get("ok", False)),
            "reason": str(container_embedding.get("reason", "")),
            "library": "mutagen" if container_embedding.get("ok") else "",
            "atoms_written": list(container_embedding.get("atoms", [])),
        }

    if signing_secret:
        # Include hmac_signed and hmac_key_id in the signed payload so
        # they cannot be flipped without invalidating the signature.
        manifest["hmac_signed"] = True
        if key_id:
            manifest["hmac_key_id"] = str(key_id)
        manifest["hmac_sha256"] = sign_manifest_hmac(manifest, signing_secret)
    else:
        manifest["hmac_sha256"] = ""
        manifest["hmac_signed"] = False
        if key_id:
            manifest["hmac_key_id"] = str(key_id)

    return manifest


import contextlib

@contextlib.contextmanager
def _exclusive_file_lock(lock_path: Path, timeout_sec: float = 10.0):
    """
    Cross-platform exclusive lock on a sibling file.
    POSIX: fcntl.flock. Windows: msvcrt.locking on first byte.
    Blocks up to timeout_sec; raises TimeoutError if not acquired.
    """
    import errno as _errno
    import time as _time

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        deadline = _time.monotonic() + max(0.1, float(timeout_sec))
        if platform.system().lower() == "windows":
            import msvcrt
            while True:
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if _time.monotonic() > deadline:
                        raise TimeoutError(f"could not acquire ledger lock: {lock_path}")
                    _time.sleep(0.05)
            try:
                yield
            finally:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in (_errno.EAGAIN, _errno.EACCES):
                        raise
                    if _time.monotonic() > deadline:
                        raise TimeoutError(f"could not acquire ledger lock: {lock_path}")
                    _time.sleep(0.05)
            try:
                yield
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
    finally:
        os.close(fd)


def _read_last_ledger_hash(lp: Path, max_scan_bytes: int = 8 * 1024 * 1024) -> str:
    """
    Return `entry_hash` of the last valid JSONL entry, or a sentinel.
    Reads the whole file when small; windows backwards otherwise so a >64KB
    final line is parsed correctly.
    """
    size = lp.stat().st_size
    if size <= max_scan_bytes:
        raw = lp.read_bytes()
        for line in reversed(raw.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                return "UNVERIFIED_PRIOR_TAIL"
            if isinstance(obj, dict) and obj.get("entry_hash"):
                return str(obj["entry_hash"])
            return "UNVERIFIED_PRIOR_TAIL"
        return "GENESIS"

    window = 65536
    with open(lp, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        end = fh.tell()
        while end > 0:
            start = max(0, end - window)
            fh.seek(start)
            chunk = fh.read(end - start)
            if start > 0:
                nl = chunk.find(b"\n")
                if nl < 0:
                    end = start
                    window *= 2
                    continue
                chunk = chunk[nl + 1:]
            for line in reversed(chunk.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    return "UNVERIFIED_PRIOR_TAIL"
                if isinstance(obj, dict) and obj.get("entry_hash"):
                    return str(obj["entry_hash"])
                return "UNVERIFIED_PRIOR_TAIL"
            end = start
            window *= 2
    return "GENESIS"


def append_forensic_ledger(
    ledger_path: str | Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Append a tamper-evident hash-chained entry to a JSONL ledger.
    Each entry links to `prev_entry_hash` so removing or altering prior
    records breaks the chain.
    """
    lp = Path(ledger_path).resolve()
    lp.parent.mkdir(parents=True, exist_ok=True)
    lock_path = lp.with_name(lp.name + ".lock")

    with _exclusive_file_lock(lock_path, timeout_sec=10.0):
        prev_hash = "GENESIS"
        if lp.is_file() and lp.stat().st_size > 0:
            prev_hash = _read_last_ledger_hash(lp)

        artifact = manifest.get("artifact") if isinstance(manifest.get("artifact"), Mapping) else {}
        rec_win = manifest.get("recording_window") if isinstance(manifest.get("recording_window"), Mapping) else {}
        det_sum = manifest.get("detection_summary") if isinstance(manifest.get("detection_summary"), Mapping) else {}

        entry: dict[str, Any] = {
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prev_entry_hash": prev_hash,
            "event_id": manifest.get("event_id", ""),
            "camera": det_sum.get("camera", ""),
            "filename": artifact.get("filename", ""),
            "path": artifact.get("path", ""),
            "size_bytes": artifact.get("size_bytes", 0),
            "artifact_sha256": artifact.get("sha256", ""),
            "started": rec_win.get("started", ""),
            "ended": rec_win.get("ended", ""),
            "hmac_signed": bool(manifest.get("hmac_signed", False)),
            "hmac_sha256": manifest.get("hmac_sha256", ""),
        }
        entry["entry_hash"] = hashlib.sha256(_canonical_json_bytes(entry)).hexdigest()

        tmp_path = lp.with_name(f".{lp.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        existing_bytes = lp.read_bytes() if lp.is_file() else b""
        new_line = (json.dumps(entry, separators=(",", ":"), ensure_ascii=True) + "\n").encode("utf-8")

        try:
            with open(tmp_path, "wb") as out_fh:
                if existing_bytes:
                    out_fh.write(existing_bytes)
                out_fh.write(new_line)
                out_fh.flush()
                os.fsync(out_fh.fileno())
            os.replace(tmp_path, lp)
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

    return entry


def export_video_forensics(
    video_path: str,
    *,
    output_sidecar_path: Optional[str] = None,
    ledger_path: Optional[str | Path] = None,
    event_id: Optional[str] = None,
    camera: str = "",
    primary_class: str = "",
    track_id: int = 0,
    confidence: float = 0.0,
    started_iso: Optional[str] = None,
    ended_iso: Optional[str] = None,
    duration_sec: Optional[float] = None,
    origin: Optional[Mapping[str, Any]] = None,
    processor_ctx: Optional[Mapping[str, Any]] = None,
    write_sidecar: bool = True,
    sample_frames: bool = True,
    sample_count: int = 8,
    signing_secret: Optional[str] = None,
    key_id: Optional[str] = None,
    container_embedding: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """
    Generate MP4 provenance manifest, optionally write sidecar JSON atomically,
    and optionally append to the hash-chained JSONL ledger.
    """
    p = Path(video_path).resolve()
    manifest = build_video_manifest(
        str(p),
        event_id=event_id,
        camera=camera,
        primary_class=primary_class,
        track_id=track_id,
        confidence=confidence,
        started_iso=started_iso,
        ended_iso=ended_iso,
        duration_sec=duration_sec,
        origin=origin,
        processor_ctx=processor_ctx,
        sample_frames=sample_frames,
        sample_count=sample_count,
        signing_secret=signing_secret,
        key_id=key_id,
        container_embedding=container_embedding,
    )

    sidecar_target = Path(output_sidecar_path).resolve() if output_sidecar_path else Path(f"{p}.forensic.json")
    if write_sidecar:
        tmp_sidecar = sidecar_target.with_name(f".{sidecar_target.name}.{os.getpid()}.tmp")
        payload_bytes = (json.dumps(manifest, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
        with open(tmp_sidecar, "wb") as fh:
            fh.write(payload_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_sidecar, sidecar_target)

    ledger_entry: Optional[dict[str, Any]] = None
    if ledger_path is not None:
        ledger_entry = append_forensic_ledger(ledger_path, manifest)

    artifact = manifest.get("artifact") or {}
    return {
        "ok": True,
        "artifact_sha256": artifact.get("sha256", ""),
        "sidecar_path": str(sidecar_target) if write_sidecar else None,
        "ledger_entry_hash": ledger_entry.get("entry_hash") if ledger_entry else None,
        "hmac_signed": bool(manifest.get("hmac_sha256")),
        "manifest": manifest,
    }


def process_video_with_forensics(
    video_path: str,
    output_video_path: Optional[str] = None,
    *,
    watermark_enabled: bool = True,
    watermark_position: str = "bottom_left",
    watermark_compact: str | bool = "auto",
    watermark_transparency: float = 0.72,
    primary_class: str = "",
    track_id: int = 0,
    confidence: float = 0.0,
    event_id: Optional[str] = None,
    origin: Optional[Mapping[str, Any]] = None,
    embed_container_tags: bool = True,
    write_sidecar: bool = True,
    signing_secret: Optional[str] = None,
    sample_frame_hashes: bool = True,
    ledger_path: Optional[str | Path] = None,
    started_iso: Optional[str] = None,
    ended_iso: Optional[str] = None,
    duration_sec: Optional[float] = None,
    config: Optional[ForensicConfig] = None,
) -> dict[str, Any]:
    """
    Non-destructive MP4 forensic hook: never re-encodes or mutates the video
    bitstream, writes `<video>.forensic.json` sidecar (when enabled), and
    appends to the chained forensic ledger when `ledger_path` is provided.
    """
    target_video = output_video_path or video_path
    cfg_obj = config if config is not None else ForensicConfig()
    # The keyword argument wins over the config object for parity with the
    # historic bipod-live call site; also persist it for downstream use.
    cfg_obj.watermark_enabled = bool(watermark_enabled)
    cfg_obj.watermark_position = str(watermark_position)
    cfg_obj.watermark_compact = watermark_compact
    try:
        cfg_obj.watermark_transparency = float(watermark_transparency)
    except (TypeError, ValueError):
        pass
    cfg_obj.embed_container_metadata = bool(embed_container_tags)
    effective_secret = signing_secret or resolve_signing_secret(cfg_obj.hmac_key, env_var=cfg_obj.hmac_key_env)
    effective_ledger = ledger_path
    if effective_ledger is None and cfg_obj.ledger_enabled:
        parent_dir = Path(target_video).resolve().parent
        # Default ledger at archive root if a parent named Bipod_Events exists, else video dir
        for anc in [parent_dir, *parent_dir.parents]:
            if anc.name.lower().startswith("bipod_events"):
                effective_ledger = anc / cfg_obj.ledger_filename
                break
        if effective_ledger is None:
            effective_ledger = parent_dir / cfg_obj.ledger_filename

    camera_name = ""
    if isinstance(origin, Mapping):
        camera_name = str(origin.get("camera") or "")

    embedding_result: Optional[dict[str, Any]] = None
    if bool(cfg_obj.embed_container_metadata):
        # Embed BEFORE building the manifest so artifact.sha256 covers the
        # final bytes; sha256_pre_embed records the original input hash.
        provisional_event_id = event_id or make_event_id(
            Path(target_video).stem, int(track_id), primary_class or "event"
        )
        provisional = {
            "event_id": provisional_event_id,
            "software_version": BIPOD_VIDEO_VERSION,
            "origin": dict(origin) if isinstance(origin, Mapping) else {},
        }
        embedding_result = embed_mp4_tags(str(target_video), provisional)
        if not embedding_result.get("ok"):
            # Non-fatal: record the reason in the manifest, keep the chain.
            pass

    return export_video_forensics(
        target_video,
        output_sidecar_path=f"{Path(target_video).resolve()}.forensic.json",
        ledger_path=effective_ledger,
        event_id=event_id,
        camera=camera_name,
        primary_class=primary_class,
        track_id=track_id,
        confidence=confidence,
        started_iso=started_iso,
        ended_iso=ended_iso,
        duration_sec=duration_sec,
        origin=origin,
        write_sidecar=write_sidecar and cfg_obj.write_sidecar,
        sample_frames=sample_frame_hashes and cfg_obj.sample_frame_hashes,
        sample_count=cfg_obj.frame_sample_count,
        signing_secret=effective_secret,
        container_embedding=embedding_result,
    )


def verify_video_evidence(
    video_path: str,
    sidecar_path: Optional[str] = None,
    *,
    signing_secret: Optional[str] = None,
    verify_sampled_frames: bool = True,
    expect_embedded: Optional[bool] = None,
) -> tuple[bool, str]:
    """
    Verify a video file against its `.forensic.json` sidecar manifest:
      1. Video exists and SHA-256 matches `artifact.sha256`.
      2. Sidecar exists, parses as JSON, and (if signed) HMAC-SHA256 matches.
      3. Sampled frame hashes (if present and requested) match current video frames.
    Returns (ok, summary_line).
    """
    vp = Path(video_path).resolve()
    if not vp.is_file():
        return False, f"FAIL: video file not found: {vp}"

    sp = Path(sidecar_path).resolve() if sidecar_path else Path(f"{vp}.forensic.json")
    if not sp.is_file():
        return False, f"FAIL: forensic sidecar missing: {sp}"

    try:
        manifest = json.loads(sp.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"FAIL: invalid sidecar JSON ({sp}): {exc}"

    if not isinstance(manifest, dict):
        return False, "FAIL: sidecar JSON root is not an object"

    artifact = manifest.get("artifact") if isinstance(manifest.get("artifact"), dict) else {}
    expected_sha = str(artifact.get("sha256") or "").strip().lower()
    if not expected_sha:
        return False, "FAIL: sidecar missing artifact.sha256"

    actual_sha = compute_file_sha256(str(vp)).lower()
    if actual_sha != expected_sha:
        return False, f"FAIL: MP4 SHA-256 mismatch (expected {expected_sha[:16]}…, got {actual_sha[:16]}…)"

    sig_status = "unsigned"
    embedded_sig = str(manifest.get("hmac_sha256") or "").strip()
    if embedded_sig:
        if signing_secret:
            expected_sig = sign_manifest_hmac(manifest, signing_secret)
            if not hmac.compare_digest(embedded_sig.lower(), expected_sig.lower()):
                return False, "FAIL: HMAC-SHA256 manifest signature mismatch (tampered or wrong key)"
            sig_status = "HMAC-verified"
        else:
            sig_status = "HMAC-present(no-key-supplied)"

    frame_status = "frames-not-checked"
    media_info = manifest.get("media_inspection") if isinstance(manifest.get("media_inspection"), dict) else {}
    samples = media_info.get("samples") if isinstance(media_info.get("samples"), list) else []
    if verify_sampled_frames and samples:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            return False, "FAIL: could not open video for sampled frame verification"
        try:
            checked = 0
            for s in samples:
                if not isinstance(s, dict):
                    continue
                f_idx = int(s.get("frame_index", -1))
                exp_f_sha = str(s.get("bgr_sha256") or "").strip().lower()
                if f_idx < 0 or not exp_f_sha:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(f_idx))
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    return False, f"FAIL: could not read sampled frame #{f_idx} during verification"
                act_f_sha = hashlib.sha256(frame.tobytes()).hexdigest().lower()
                if act_f_sha != exp_f_sha:
                    return False, f"FAIL: sampled frame #{f_idx} hash mismatch"
                checked += 1
            frame_status = f"frames-ok({checked}/{len(samples)})"
        finally:
            cap.release()

    emb = manifest.get("container_embedding") if isinstance(manifest.get("container_embedding"), dict) else None
    emb_status = "embedded" if (emb and emb.get("ok")) else "not-embedded"
    if expect_embedded is True:
        if not emb or not emb.get("ok"):
            return False, "FAIL: sidecar expects embedded container metadata but none was written"
        try:
            from mutagen.mp4 import MP4
            try:
                embedded_event = (MP4(str(vp)).get("\xa9cmt") or [""])[0]
                if str(embedded_event) != str(manifest.get("event_id", "")):
                    return False, "FAIL: embedded \xa9cmt does not match sidecar event_id"
            except ImportError:
                emb_status = "embedded(not-reverified:mutagen-unavailable)"
        except ImportError:
            emb_status = "embedded(not-reverified:mutagen-unavailable)"
    elif expect_embedded is False:
        if emb and emb.get("ok"):
            return False, "FAIL: sidecar says embedded, but expect_embedded=False"

    rec_win = manifest.get("recording_window") if isinstance(manifest.get("recording_window"), dict) else {}
    started = rec_win.get("started") or "unknown"
    return True, f"PASS (sha256={actual_sha[:16]}…; started={started}; {sig_status}; {frame_status}; {emb_status})"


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
    capture_timestamp: str = "",
    capture_timestamp_utc: str = "",
    monotonic_timestamp_sec: float | None = None,
    source_type: str = "",
    camera: str = "",
    **extra: Any,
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
        "capture_timestamp": capture_timestamp,
        "capture_timestamp_utc": capture_timestamp_utc,
        "capture_timestamp_exif": _iso_to_exif_datetime(capture_timestamp),
        "monotonic_timestamp_sec": monotonic_timestamp_sec,
        "source_type": source_type,
        "camera": camera,
    })
    for k, v in extra.items():
        if v is not None:
            record[k] = v
    return record


# ---------------------------------------------------------------------------
# Full-frame subject cropping
# ---------------------------------------------------------------------------

def crop_from_full_frame(
    frame_bgr: np.ndarray,
    xyxy: tuple[float, float, float, float] | list[float] | np.ndarray,
    padding: float = 0.15,
    min_size: int = 16,
    fallback_full_frame: bool = True,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Crop a subject box from the full frame using full-frame pixel coordinates.

    Safe when detections were produced by tiled inference because xyxy is already
    in full-frame coordinates. Returns `(crop_bgr, shifted_box_in_crop)`.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Empty full frame provided for cropping")

    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    if not (
        np.isfinite(x1)
        and np.isfinite(y1)
        and np.isfinite(x2)
        and np.isfinite(y2)
    ):
        return (
            (frame_bgr.copy(), None)
            if fallback_full_frame
            else (np.empty((0, 0, 3), dtype=frame_bgr.dtype), None)
        )

    bx1 = max(0.0, min(float(w), min(x1, x2)))
    by1 = max(0.0, min(float(h), min(y1, y2)))
    bx2 = max(0.0, min(float(w), max(x1, x2)))
    by2 = max(0.0, min(float(h), max(y1, y2)))

    bw = bx2 - bx1
    bh = by2 - by1
    if bw < 1.0 or bh < 1.0:
        return (
            (frame_bgr.copy(), None)
            if fallback_full_frame
            else (np.empty((0, 0, 3), dtype=frame_bgr.dtype), None)
        )

    pad = max(0.0, float(padding))
    cx1 = max(0, int(np.floor(bx1 - bw * pad)))
    cy1 = max(0, int(np.floor(by1 - bh * pad)))
    cx2 = min(w, int(np.ceil(bx2 + bw * pad)))
    cy2 = min(h, int(np.ceil(by2 + bh * pad)))

    if (cx2 - cx1) < min_size or (cy2 - cy1) < min_size:
        cx_mid = 0.5 * (bx1 + bx2)
        cy_mid = 0.5 * (by1 + by2)
        half_w = max(min_size * 0.5, (cx2 - cx1) * 0.5)
        half_h = max(min_size * 0.5, (cy2 - cy1) * 0.5)
        cx1 = max(0, int(np.floor(cx_mid - half_w)))
        cy1 = max(0, int(np.floor(cy_mid - half_h)))
        cx2 = min(w, int(np.ceil(cx_mid + half_w)))
        cy2 = min(h, int(np.ceil(cy_mid + half_h)))

    if cx2 <= cx1 or cy2 <= cy1:
        return (
            (frame_bgr.copy(), None)
            if fallback_full_frame
            else (np.empty((0, 0, 3), dtype=frame_bgr.dtype), None)
        )

    crop = frame_bgr[cy1:cy2, cx1:cx2].copy()
    shifted_box = (
        max(0, int(round(bx1 - cx1))),
        max(0, int(round(by1 - cy1))),
        min(crop.shape[1], int(round(bx2 - cx1))),
        min(crop.shape[0], int(round(by2 - cy1))),
    )
    return crop, shifted_box


# ---------------------------------------------------------------------------
# Primary export pipeline (zero-recompression)
# ---------------------------------------------------------------------------

def write_jpeg_sidecar(
    jpeg_path: str | Path,
    provenance: Mapping[str, Any],
    *,
    extra_fields: Mapping[str, Any] | None = None,
    logger: Any = None,
) -> Path | None:
    # Atomically write a `<jpeg_stem>.forensic.json` sidecar without touching the JPEG.
    jp = Path(jpeg_path)
    sidecar_path = jp.with_name(f"{jp.stem}.forensic.json")
    tmp_path = sidecar_path.with_name(f".{sidecar_path.name}.{os.getpid()}.tmp")
    payload: dict[str, Any] = {
        "schema_version": FORENSIC_MANIFEST_VERSION,
        "snapshot_filename": jp.name,
        "snapshot_path": str(jp.resolve()),
        "provenance": dict(provenance),
    }
    if extra_fields:
        payload.update(dict(extra_fields))
    try:
        raw = (json.dumps(payload, indent=2, ensure_ascii=True, default=str) + "\n").encode("utf-8")
        with open(tmp_path, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, sidecar_path)
        return sidecar_path
    except Exception as exc:
        if logger is not None:
            logger(f"[FORENSIC] JPEG sidecar write failed for {jp.name}: {exc}")
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        return None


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
                candidate = inject_jpeg_metadata_bytes(jpeg_bytes, updated_meta)

                if not candidate.startswith(b"\xff\xd8"):
                    raise ValueError("Metadata injection removed JPEG SOI marker")

                if not candidate.endswith(b"\xff\xd9"):
                    raise ValueError("Metadata injection removed JPEG EOI marker")

                decoded = cv2.imdecode(
                    np.frombuffer(candidate, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )

                if decoded is None:
                    raise ValueError("Metadata injection produced an undecodable JPEG")

                jpeg_bytes = candidate

            except Exception as meta_exc:
                _warn(
                    f"[FORENSIC] JPEG metadata embedding failed for {filename}: "
                    f"{meta_exc}. Saving original JPEG without embedded metadata."
                )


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
        if getattr(config, "write_sidecar", True):
            write_jpeg_sidecar(
                final_path,
                updated_meta,
                logger=_warn,
            )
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
) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Backward-compatible wrapper.

    Returns (ok, final_path, sha256):
      * ok=True  -> final_path is the written JPEG, sha256 may be "" if
                    snapshot hashing is disabled.
      * ok=False -> final_path is None, sha256 is None.
    """
    if config is None:
        config = ForensicConfig()

    snapshot_name = f"{uuid.uuid4().hex[:8]}_{track_id}.jpg"
    final_path = os.path.join(snapshot_dir, snapshot_name)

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
        return False, None, None
    return True, final_path, (snap_sha or None)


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
        type=float, default=0.85,
        help="Watermark box opacity: 1.0 = solid box, 0.0 = box not printed (text-only)",
    )
    parser.add_argument(
        "--forensic-watermark-font-size-scale",
        type=float, default=0.0,
        help="Watermark font size scaling factor (0.0 = auto)",
    )
    parser.add_argument(
        "--forensic-hmac-key-env",
        type=str, default="BIPOD_FORENSIC_HMAC_KEY",
        help="Environment variable holding optional HMAC signing secret",
    )
    parser.add_argument(
        "--forensic-no-frame-hashes",
        action="store_true", default=False,
        help="Skip sampled frame SHA-256 calculation during MP4 forensic export",
    )
    parser.add_argument(
        "--forensic-best-track-snapshots",
        action="store_true", default=False,
        help="Save highest-probability snapshot per track per event",
    )
    parser.add_argument(
        "--forensic-best-track-snapshot-mode",
        choices=["crop", "full_frame"], default="crop",
        help="Save cropped subject box from full frame or full frame",
    )
    parser.add_argument(
        "--forensic-best-track-crop-padding",
        type=float, default=0.15,
        help="Relative padding around subject box when mode=crop",
    )
    parser.add_argument(
        "--forensic-best-track-min-confidence",
        type=float, default=0.0,
        help="Minimum confidence required to save a per-track snapshot",
    )


def _cli_main(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Bipod Forensic Provenance & Verification Tool")
    add_forensic_args(parser)
    parser.add_argument("--verify-jpeg", type=str, default=None, help="Verify a Bipod JPEG snapshot")
    parser.add_argument("--expected-sha256", type=str, default=None, help="Expected SHA-256 for --verify-jpeg")
    parser.add_argument(
        "--require-capture",
        action="store_true",
        help="Fail verification if the ESP32 capture-provenance block is missing",
    )
    parser.add_argument("--verify-video", type=str, default=None, help="Verify an MP4 video against its sidecar manifest")
    parser.add_argument("--sidecar", type=str, default=None, help="Explicit path to .forensic.json sidecar")
    parser.add_argument("--hmac-key", type=str, default=None, help="Explicit HMAC signing key for verification")
    args = parser.parse_args(argv)

    if args.verify_jpeg:
        ok, msg = verify_jpeg_snapshot(
            args.verify_jpeg,
            expected_sha256=args.expected_sha256,
            require_capture=args.require_capture,
        )
        print(f"[{'OK' if ok else 'FAIL'}] {msg}")
        return 0 if ok else 1

    if args.verify_video:
        secret = resolve_signing_secret(args.hmac_key, env_var=args.forensic_hmac_key_env)
        ok, msg = verify_video_evidence(args.verify_video, sidecar_path=args.sidecar, signing_secret=secret)
        print(msg)
        return 0 if ok else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())


# ---------------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------------

__all__ = [
    # Constants
    "BIPOD_SOFTWARE_NAME", "BIPOD_BRAND_NAME", "BIPOD_VIDEO_VERSION",
    "XMP_NAMESPACE_URI", "CAPTURE_NAMESPACE_URI",
    "DEFAULT_CONFIG_FILENAME", "FORENSIC_MANIFEST_VERSION",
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
    # Watermark & cropping
    "apply_forensic_watermark", "crop_from_full_frame",
    # JPEG injection
    "inject_jpeg_metadata_bytes",
    # Provenance / export
    "build_snapshot_provenance",
    "export_forensic_snapshot",
    "write_jpeg_sidecar",
    "process_snapshot_with_forensics",
    # MP4 forensic chain
    "resolve_signing_secret",
    "sign_manifest_hmac",
    "collect_clock_sync_info",
    "sample_video_frame_hashes",
    "build_video_manifest",
    "append_forensic_ledger",
    "export_video_forensics",
    "process_video_with_forensics",
    "verify_video_evidence",
    # Event IDs
    "make_event_id", "generate_event_id",
    # CLI
    "add_forensic_args",
    # Extraction / verification
    "extract_jpeg_metadata_bytes",
    "extract_capture_provenance",
    "verify_jpeg_snapshot",
]
