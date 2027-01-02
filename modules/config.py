"""Configuration loading, validation, path, and time helpers for Bipod Live."""
from __future__ import annotations

import logging
import os
import re
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

VERSION = "4.3"
SCRIPT_DIR = Path(__file__).resolve().parent.parent

READY_SENTINEL = "__BIPOD_READY__"
HEARTBEAT_SENTINEL = "__BIPOD_INFER_HEARTBEAT__"
PERFORMANCE_SENTINEL = "__BIPOD_INFER_PERFORMANCE__"
DEFAULT_TZ_POSIX = "NZST-12NZDT,M9.5.0,M4.1.0/3"
TIMELAPSE_ROOT_NAME = "Bipod_Timelapse"
DEFAULT_FOLDER_ORDER: list[str] = ["label", "date", "camera"]

_SAFE_LABEL_RE = re.compile(r"[^a-z0-9+ _\-]", re.IGNORECASE)


class LocalTimeFormatter(logging.Formatter):
    """Formatter that renders log timestamps in the local/system timezone.

    On Windows time.tzset() does not exist, so os.environ["TZ"] alone
    does not affect logging timestamps. Using datetime.fromtimestamp()
    with the current system timezone gives the correct local time.
    """

    def formatTime(self, record, datefmt=None):
        dt = datetime.fromtimestamp(record.created)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]


def apply_timezone(tz_posix: str | None) -> str:
    """Apply single POSIX TZ string to process environment before logging/spawning."""
    tz_value = str(tz_posix or DEFAULT_TZ_POSIX).strip() or DEFAULT_TZ_POSIX
    if sys.platform == "win32":
        # Windows C runtime doesn't understand POSIX TZ strings like
        # "NZST-12NZDT,M9.5.0,M4.1.0/3". Setting os.environ["TZ"] to such
        # a value causes localtime() to fall back to UTC. Unset it so
        # Windows uses the system timezone instead.
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = tz_value
        try:
            time.tzset()
        except AttributeError:
            pass
    return tz_value


def now_iso() -> str:
    """Local ISO-8601 timestamp using the configured POSIX timezone."""
    return datetime.now().isoformat(timespec="seconds")


def now_iso_utc() -> str:
    """Archival UTC ISO-8601 timestamp for SQLite storage."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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


def resolve_path(value: str | Path, base: Path = SCRIPT_DIR) -> Path:
    p = Path(os.path.expandvars(str(value))).expanduser()
    return (p if p.is_absolute() else base / p).resolve()


def resolve_log_path(cfg: dict[str, Any]) -> Path:
    log_cfg = cfg.get("logging", {})
    if isinstance(log_cfg, dict) and log_cfg.get("file"):
        return resolve_path(log_cfg["file"])
    rec_cfg = cfg.get("recording", {})
    output_dir = rec_cfg.get("output_dir", "Bipod_Events") if isinstance(rec_cfg, dict) else "Bipod_Events"
    return resolve_path(output_dir) / "bipod.log"


def safe_name(value) -> str:
    value = str(value)
    return "".join(
        c if c.isalnum() or c in "-_"
        else "_"
        for c in value
    ).strip("_") or "camera"


def _sanitise_label(name: str) -> str:
    return _SAFE_LABEL_RE.sub("_", name).strip() or "unclassified"


def _resolve_folder_order(raw_order: Any) -> list[str]:
    if raw_order is None or not isinstance(raw_order, list):
        return list(DEFAULT_FOLDER_ORDER)
    allowed = {"label", "date", "camera"}
    out: list[str] = []
    for item in raw_order:
        tok = str(item).strip().lower()
        if tok in allowed and tok not in out:
            out.append(tok)
    return out


def _get_snapshot_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Read snapshot config supporting both 'snapshots' and 'snapshot' keys."""
    if not isinstance(cfg, dict):
        return {}
    for key in ("snapshots", "snapshot"):
        val = cfg.get(key)
        if isinstance(val, dict):
            return val
    return {}


def load_config(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load configuration files (pip install PyYAML)")
    with path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}
    if not isinstance(cfg, dict):
        raise ValueError("Configuration root must be a YAML mapping")
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    def _ensure_dict(val: Any, msg: str) -> dict[str, Any]:
        if not isinstance(val, dict):
            raise ValueError(msg)
        return val

    def _check_range(
        val: float | int,
        msg: str,
        *,
        gt: float | None = None,
        ge: float | None = None,
        lo: float | None = None,
        hi: float | None = None,
        lo_inclusive: bool = True,
        hi_inclusive: bool = True,
    ) -> None:
        v = float(val)
        if gt is not None and not (v > gt):
            raise ValueError(msg)
        if ge is not None and not (v >= ge):
            raise ValueError(msg)
        if lo is not None:
            if not (v >= lo if lo_inclusive else v > lo):
                raise ValueError(msg)
        if hi is not None:
            if not (v <= hi if hi_inclusive else v < hi):
                raise ValueError(msg)

    def _validate_timelapse_settings(tl_map: dict[str, Any], context: str) -> None:
        if "interval_seconds" in tl_map:
            _check_range(
                tl_map["interval_seconds"],
                f"{context}.interval_seconds must be between 2 and 86400",
                lo=2.0,
                hi=86400.0,
            )
        if "jpeg_quality" in tl_map:
            _check_range(
                int(tl_map["jpeg_quality"]),
                f"{context}.jpeg_quality must be 1..100",
                lo=1.0,
                hi=100.0,
            )

    if "timezone" in cfg and cfg["timezone"] is not None and not str(cfg["timezone"]).strip():
        raise ValueError("timezone must be a non-empty POSIX TZ string")

    cameras = cfg.get("cameras")
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError("Configure at least one camera under 'cameras'")

    for name, item in cameras.items():
        cam = _ensure_dict(item, f"Camera {name!r} must be a mapping")
        if "source" not in cam or cam["source"] in (None, ""):
            raise ValueError(f"Camera {name!r} must have a non-empty 'source'")
        aud = cam.get("audio")
        if aud is not None:
            aud_map = _ensure_dict(aud, f"Camera {name!r} audio must be a mapping")
            has_host_mic = str(aud_map.get("source") or "").strip().lower() in (
                "host_mic",
                "local",
                "mic",
            ) or bool(str(aud_map.get("device") or "").strip())
            if (
                aud_map.get("enabled")
                and not str(aud_map.get("url") or "").strip()
                and not has_host_mic
            ):
                raise ValueError(
                    f"Camera {name!r} audio.url is required when audio.enabled is true"
                    " (unless using host_mic/device)"
                )
            fmt = str(aud_map.get("format", "wav")).strip().lower()
            if fmt not in {"wav", "s16le", "aac", "ogg"}:
                raise ValueError(f"Camera {name!r} audio.format must be one of: wav, s16le, aac, ogg")
        if "confidence" in cam:
            _check_range(
                cam["confidence"],
                f"Camera {name!r} confidence must be >0 and <=1",
                lo=0.0,
                hi=1.0,
                lo_inclusive=False,
            )
        if "interval" in cam:
            _check_range(cam["interval"], f"Camera {name!r} interval must be >0", gt=0.0)
        if "frame_mode" in cam and cam["frame_mode"] is not None:
            fm = str(cam["frame_mode"]).strip().lower()
            if fm not in {"auto", "resize", "tile"}:
                raise ValueError(f"Camera {name!r} frame_mode must be one of: auto, resize, tile")
        if "auto_max" in cam and cam["auto_max"] is not None:
            _check_range(int(cam["auto_max"]), f"Camera {name!r} auto_max must be >=0", ge=0.0)
        for list_key in ("classes", "exclude", "exclude_classes"):
            if list_key in cam and cam[list_key] is not None and not isinstance(cam[list_key], list):
                raise ValueError(f"Camera {name!r} {list_key} must be a YAML list")

        tl = item.get("timelapse")
        if tl is not None:
            tl_map = _ensure_dict(tl, f"Camera {name!r} timelapse must be a mapping")
            _validate_timelapse_settings(tl_map, f"Camera {name!r} timelapse")

        jf = item.get("junk_filter")
        if jf is not None:
            jf_map = _ensure_dict(jf, f"Camera {name!r} junk_filter must be a mapping")
            if "min_resolution" in jf_map:
                _check_range(
                    int(jf_map["min_resolution"]),
                    f"Camera {name!r} junk_filter.min_resolution must be >= 16",
                    ge=16.0,
                )
            if "log_interval_seconds" in jf_map:
                _check_range(
                    jf_map["log_interval_seconds"],
                    f"Camera {name!r} junk_filter.log_interval_seconds must be >= 1",
                    ge=1.0,
                )

    global_jf = _ensure_dict(cfg.get("junk_filter", {}), "'junk_filter' must be a YAML mapping")
    if "min_resolution" in global_jf:
        _check_range(int(global_jf["min_resolution"]), "junk_filter.min_resolution must be >= 16", ge=16.0)
    if "log_interval_seconds" in global_jf:
        _check_range(global_jf["log_interval_seconds"], "junk_filter.log_interval_seconds must be >= 1", ge=1.0)

    detection = cfg.get("detection", {})
    for list_key in ("classes", "exclude", "exclude_classes"):
        if list_key in detection and detection[list_key] is not None and not isinstance(detection[list_key], list):
            raise ValueError(f"detection.{list_key} must be a YAML list")
    _check_range(
        detection.get("confidence", 0.4),
        "detection.confidence must be >0 and <=1",
        lo=0.0,
        hi=1.0,
        lo_inclusive=False,
    )
    _check_range(
        detection.get("confidence_floor", 0.25),
        "detection.confidence_floor must be >0 and <=1",
        lo=0.0,
        hi=1.0,
        lo_inclusive=False,
    )
    _check_range(detection.get("interval", 1.0), "detection.interval must be >0", gt=0.0)
    _check_range(int(detection.get("imgsz", 640)), "detection.imgsz must be >0", gt=0.0)
    if "frame_mode" in detection and detection["frame_mode"] is not None:
        dfm = str(detection["frame_mode"]).strip().lower()
        if dfm not in {"auto", "resize", "tile"}:
            raise ValueError("detection.frame_mode must be one of: auto, resize, tile")
    if "auto_max" in detection and detection["auto_max"] is not None:
        _check_range(int(detection["auto_max"]), "detection.auto_max must be >=0", ge=0.0)
    overlap = int(detection.get("tile_overlap", 128))
    tile = int(detection.get("tile_size", 640))
    if tile > 0 and not 0 <= overlap < tile:
        raise ValueError("detection.tile_overlap must be >=0 and smaller than tile_size")

    tracking = _ensure_dict(cfg.get("tracking", {}), "'tracking' must be a YAML mapping")
    for key, bound_lo, bound_hi in (
        ("activation_threshold", 0.0, 1.0),
        ("minimum_iou_threshold", 0.0, 1.0),
        ("high_conf_det_threshold", 0.0, 1.0),
    ):
        if key in tracking:
            _check_range(tracking[key], f"tracking.{key} must be between {bound_lo} and {bound_hi}", lo=bound_lo, hi=bound_hi)
    if "minimum_consecutive_frames" in tracking:
        _check_range(
            int(tracking["minimum_consecutive_frames"]),
            "tracking.minimum_consecutive_frames must be >= 1",
            ge=1.0,
        )
    if "lost_track_buffer" in tracking:
        _check_range(
            int(tracking["lost_track_buffer"]),
            "tracking.lost_track_buffer must be >= 1",
            ge=1.0,
        )

    recording = cfg.get("recording", {})
    _check_range(recording.get("fps", 15), "recording.fps must be >0", gt=0.0)
    if "folder_order" in recording and recording["folder_order"] is not None:
        fo = recording["folder_order"]
        if not isinstance(fo, list):
            raise ValueError("recording.folder_order must be a list of tokens from: label, date, camera")
        allowed_tokens = {"label", "date", "camera"}
        seen_tokens: set[str] = set()
        for tok in fo:
            t_str = str(tok).strip().lower()
            if t_str not in allowed_tokens:
                raise ValueError(
                    f"Unsupported recording.folder_order token {tok!r}; allowed: label, date, camera"
                )
            if t_str in seen_tokens:
                raise ValueError(f"Duplicate token {tok!r} in recording.folder_order")
            seen_tokens.add(t_str)
    for key, default_val in (
        ("prebuffer_seconds", 8),
        ("prebuffer_max_mb", 128),
        ("post_event_seconds", 15),
        ("max_event_seconds", 3600),
    ):
        _check_range(recording.get(key, default_val), f"recording.{key} must be >=0", ge=0.0)

    tracks = _ensure_dict(cfg.get("tracks", {}), "'tracks' must be a YAML mapping")
    _check_range(tracks.get("expiry_seconds", 15), "tracks.expiry_seconds must be >0", gt=0.0)
    _check_range(tracks.get("min_duration_seconds", 0), "tracks.min_duration_seconds must be >=0", ge=0.0)

    timelapse = _ensure_dict(cfg.get("timelapse", {}), "'timelapse' must be a YAML mapping")
    _validate_timelapse_settings(timelapse, "timelapse")
    if "min_free_disk_gb" in timelapse:
        _check_range(timelapse["min_free_disk_gb"], "timelapse.min_free_disk_gb must be >=0", ge=0.0)

    for snap_key in ("snapshots", "snapshot"):
        if snap_key in cfg and cfg[snap_key] is not None:
            scfg = _ensure_dict(cfg[snap_key], f"'{snap_key}' must be a YAML mapping")
            if "mode" in scfg and str(scfg["mode"]).strip().lower() not in {"crop", "full"}:
                raise ValueError(f"{snap_key}.mode must be 'crop' or 'full'")
            if "crop_padding" in scfg:
                _check_range(scfg["crop_padding"], f"{snap_key}.crop_padding must be >= 0.0", ge=0.0)
            if "min_confidence" in scfg:
                _check_range(
                    scfg["min_confidence"],
                    f"{snap_key}.min_confidence must be between 0.0 and 1.0",
                    lo=0.0,
                    hi=1.0,
                )
            if "jpeg_quality" in scfg:
                _check_range(
                    int(scfg["jpeg_quality"]),
                    f"{snap_key}.jpeg_quality must be 1..100",
                    lo=1.0,
                    hi=100.0,
                )

    storage = cfg.get("storage", {})
    trigger = float(storage.get("cleanup_trigger_percent", 95))
    target = float(storage.get("cleanup_target_percent", 85))
    if not 0 < target < trigger <= 100:
        raise ValueError("Storage cleanup_target_percent must be below trigger and trigger <=100")
    _check_range(storage.get("max_size_gb", 100), "storage.max_size_gb must be >=0", ge=0.0)
    _check_range(storage.get("minimum_free_disk_gb", 10), "storage.minimum_free_disk_gb must be >=0", ge=0.0)

    health = cfg.get("health", {})
    _check_range(health.get("model_load_timeout_seconds", 180), "health.model_load_timeout_seconds must be >0", gt=0.0)
    _check_range(health.get("inference_timeout_seconds", 90), "health.inference_timeout_seconds must be >0", gt=0.0)
    _check_range(health.get("camera_frame_timeout_seconds", 45), "health.camera_frame_timeout_seconds must be >0", gt=0.0)

    rclone = _ensure_dict(cfg.get("rclone", {}), "'rclone' must be a YAML mapping")
    for key in ("enabled", "upload_videos", "upload_snapshots"):
        if key in rclone and not isinstance(rclone[key], bool):
            raise ValueError(f"rclone.{key} must be true or false")
    if rclone.get("enabled", False):
        destination = str(rclone.get("destination") or "").strip()
        if not destination or ":" not in destination:
            raise ValueError("rclone.destination must be an rclone remote path such as 'remote:folder'")
        if not rclone.get("upload_videos", True) and not rclone.get("upload_snapshots", True):
            raise ValueError("Enable at least one of rclone.upload_videos or rclone.upload_snapshots")
        executable = str(rclone.get("executable", "rclone")).strip()
        if not executable:
            raise ValueError("rclone.executable must be a non-empty command or path")
        if shutil.which(executable) is None:
            raise ValueError(f"rclone.enabled is true but executable {executable!r} was not found")
        config_file = rclone.get("config_file")
        if config_file is not None and not resolve_path(config_file).is_file():
            raise ValueError("rclone.config_file must point to an existing rclone.conf file")
        _check_range(
            rclone.get("upload_timeout_seconds", 600),
            "rclone.upload_timeout_seconds must be >0",
            gt=0.0,
        )
        _check_range(
            rclone.get("shutdown_timeout_seconds", 30),
            "rclone.shutdown_timeout_seconds must be >0",
            gt=0.0,
        )
