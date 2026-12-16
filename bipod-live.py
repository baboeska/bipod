#!/usr/bin/env python3
"""Bipod Live v4.24 - supervised multi-camera event recorder (unified backends).
1823-16122026

Architecture:
  * One restartable capture process per camera (RTSP/HTTP/OpenCV reconnection,
    optional junk-frame prefilter before IPC).
  * One supervised inference process sharing a single backend detector
    (`ov`, `rtx`, `rknn`, or `auto`) across all cameras.
  * Main process owns event recording, pre-event buffers, SQLite archive,
    per-camera timelapse scheduling, peak-confidence track snapshots,
    stationary vehicle gating, and cleanup.
  * Bounded IPC queues with active request/generation tracking and recovery.
"""
from __future__ import annotations

import asyncio
import argparse
import csv
import faulthandler
import logging
import multiprocessing as mp
import os
import queue
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

VERSION = "4.24"

_PERF_PATCHED_V4 = True
SCRIPT_DIR = Path(__file__).resolve().parent
LOG = logging.getLogger("bipod")

READY_SENTINEL = "__BIPOD_READY__"
HEARTBEAT_SENTINEL = "__BIPOD_INFER_HEARTBEAT__"
DEFAULT_TZ_POSIX = "NZST-12NZDT,M9.5.0,M4.1.0/3"
TIMELAPSE_ROOT_NAME = "Bipod_Timelapse"
DEFAULT_FOLDER_ORDER: list[str] = ["label", "date", "camera"]


def apply_timezone(tz_posix: str | None) -> str:
    """Apply single POSIX TZ string to process environment before logging/spawning."""
    tz_value = str(tz_posix or DEFAULT_TZ_POSIX).strip() or DEFAULT_TZ_POSIX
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


def resolve_path(value: str | Path, base: Path = SCRIPT_DIR) -> Path:
    p = Path(os.path.expandvars(str(value))).expanduser()
    return (p if p.is_absolute() else base / p).resolve()


def safe_name(value) -> str:
    value = str(value)
    return "".join(
        c if c.isalnum() or c in "-_"
        else "_"
        for c in value
    ).strip("_") or "camera"


_SAFE_LABEL_RE = re.compile(r"[^a-z0-9+ _\-]", re.IGNORECASE)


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
    """Read canonical 'snapshots' config mapping."""
    if not isinstance(cfg, dict):
        return {}
    val = cfg.get("snapshots")
    return val if isinstance(val, dict) else {}


def _crop_frame_with_padding(
    frame: np.ndarray,
    xyxy: list[float] | tuple[float, ...] | None,
    padding: float = 0.15,
    fallback_full_frame: bool = True,
) -> np.ndarray:
    """Crop a padded bounding box from frame; fall back to full frame if invalid."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return frame
    if not xyxy or len(xyxy) < 4:
        return frame if fallback_full_frame else np.empty((0, 0, 3), dtype=frame.dtype)

    h, w = frame.shape[:2]
    try:
        x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
    except (TypeError, ValueError):
        return frame if fallback_full_frame else np.empty((0, 0, 3), dtype=frame.dtype)

    if x2 <= x1 or y2 <= y1:
        return frame if fallback_full_frame else np.empty((0, 0, 3), dtype=frame.dtype)

    bw = x2 - x1
    bh = y2 - y1
    pad = max(0.0, float(padding))
    px1 = max(0, int(np.floor(x1 - bw * pad)))
    py1 = max(0, int(np.floor(y1 - bh * pad)))
    px2 = min(w, int(np.ceil(x2 + bw * pad)))
    py2 = min(h, int(np.ceil(y2 + bh * pad)))

    if px2 <= px1 or py2 <= py1:
        return frame if fallback_full_frame else np.empty((0, 0, 3), dtype=frame.dtype)

    return frame[py1:py2, px1:px2]


def _write_plain_jpeg_atomic(image: np.ndarray, final_path: Path, quality: int = 85) -> bool:
    """Encode a BGR numpy image as a plain JPEG and write atomically."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return False
    q = max(1, min(100, int(quality)))
    ok, enc = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok or enc is None:
        return False
    tmp_path = final_path.parent / f".{final_path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        final_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_bytes(enc.tobytes())
        os.replace(tmp_path, final_path)
        return True
    except OSError:
        tmp_path.unlink(missing_ok=True)
        return False


class FfmpegPipeWriter:
    """VideoWriter-compatible adapter piping raw BGR frames to ffmpeg.

    `codec` is passed straight to ffmpeg's -c:v, so hardware encoders are
    selectable per platform without touching OpenCV's build. Examples:
      - h264_rkmpp    (Rockchip MPP, RK3568)
      - h264_v4l2m2m  (generic ARM Linux)
      - h264_vaapi    (Intel/AMD Linux)
      - h264_nvenc    (NVIDIA)
      - h264_qsv      (Intel)
      - h264_mf       (Windows Media Foundation)
    """

    def __init__(
        self,
        path: Path,
        fps: float,
        width: int,
        height: int,
        codec: str = "libx264",
        ffmpeg_bin: str = "ffmpeg",
        extra_args: list[str] | None = None,
    ) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self._proc: subprocess.Popen | None = None
        self._broken = False
        args = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", str(float(fps)),
            "-i", "-",
            "-an", "-c:v", codec,
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-pix_fmt", "yuv420p",
            *(extra_args or []),
            str(self.path),
        ]
        try:
            self._proc = subprocess.Popen(
                args,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError:
            self._broken = True

    def isOpened(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and not self._broken

    def write(self, frame: np.ndarray) -> None:
        if not self.isOpened() or frame is None:
            self._broken = True
            return
        buf = frame if frame.flags["C_CONTIGUOUS"] else np.ascontiguousarray(frame)
        try:
            self._proc.stdin.write(buf.data)
        except (BrokenPipeError, OSError):
            self._broken = True

    def release(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        self._proc = None


def _make_video_writer(path: Path, fps: float, w: int, h: int, rec_cfg: dict[str, Any]):
    """Resolve encoder config to a writer, falling back safely.

    recording.encoder accepts:
      - "mp4v"             : current safe default (software MPEG-4)
      - "auto"             : try OpenCV software H.264 (avc1), then mp4v
      - "ffmpeg:<codec>"   : pipe to ffmpeg -c:v <codec> (hardware or software)
    """
    encoder = str(rec_cfg.get("encoder", rec_cfg.get("fourcc", "mp4v"))).strip().lower()

    if encoder in {"mp4v", "mp4"}:
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        return wr if wr.isOpened() else None

    if encoder.startswith("ffmpeg:"):
        codec = encoder.split(":", 1)[1].strip()
        if not codec:
            LOG.error("recording.encoder='ffmpeg:' with empty codec; falling back to mp4v")
        else:
            wr = FfmpegPipeWriter(path, fps, w, h, codec=codec)
            if wr.isOpened():
                return wr
            wr.release()
            LOG.warning("ffmpeg encoder %r failed to open; falling back to OpenCV", codec)

    # Backward-compat: if user set a non-mp4v fourcc explicitly, honor it.
    if "encoder" not in rec_cfg and "fourcc" in rec_cfg:
        explicit = str(rec_cfg["fourcc"]).strip()
        if explicit and explicit.lower() not in {"mp4v", "mp4"}:
            wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*explicit), fps, (w, h))
            if wr.isOpened():
                return wr
            wr.release()

    for cc in ("avc1", "mp4v"):
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*cc), fps, (w, h))
        if wr.isOpened():
            return wr
        wr.release()
    return None


CLASS_PRIORITY: list[str] = [
    "person",
    "car", "truck", "bus", "motorcycle", "bicycle", "train", "boat",
    "cow", "sheep", "horse", "bird", "dog", "cat",
]
_CLASS_PRIORITY_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_PRIORITY)}


def build_event_label(classes_seen: set[str]) -> str:
    """Build deterministic '+'-joined label ordered by priority group."""
    if not classes_seen:
        return "unclassified"

    def sort_key(name: str) -> tuple[int, str]:
        norm = str(name).strip()
        idx = _CLASS_PRIORITY_INDEX.get(norm.lower())
        if idx is not None:
            return (idx, "")
        return (len(CLASS_PRIORITY), norm.lower())

    ordered = sorted(classes_seen, key=sort_key)
    return "+".join(_sanitise_label(n) for n in ordered)


def is_junk_frame(
    frame: np.ndarray,
    min_resolution: int = 120,
    small_64: np.ndarray | None = None,
    small_gray_64: np.ndarray | None = None,
) -> str | None:
    """Reject empty, tiny, extreme-aspect, black, uniform, or blown-white frames."""
    if frame is None or frame.size == 0:
        return "empty"

    h, w = frame.shape[:2]
    if min(h, w) < max(16, int(min_resolution)):
        return f"resolution_too_small ({w}x{h})"

    aspect = w / h if h else 0.0
    if aspect < 0.25 or aspect > 4.0:
        return f"aspect_ratio_out_of_range ({aspect:.2f})"

    if small_gray_64 is not None:
        grey = small_gray_64
    else:
        small = small_64 if small_64 is not None else cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    mean_val = float(grey.mean())
    std_val = float(grey.std())

    if mean_val < 8.0 and std_val < 5.0:
        return f"black_frame (mean={mean_val:.1f} std={std_val:.1f})"
    if std_val < 5.0:
        return f"uniform_frame (std={std_val:.1f})"
    if mean_val > 245.0 and std_val < 5.0:
        return f"white_frame (mean={mean_val:.1f} std={std_val:.1f})"
    return None


def load_config(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load configuration files (pip install PyYAML)")
    with path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}
    if not isinstance(cfg, dict):
        raise ValueError("Configuration root must be a YAML mapping")
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    if "timezone" in cfg and cfg["timezone"] is not None and not str(cfg["timezone"]).strip():
        raise ValueError("timezone must be a non-empty POSIX TZ string")

    cameras = cfg.get("cameras")
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError("Configure at least one camera under 'cameras'")
    for name, item in cameras.items():
        if not isinstance(item, dict) or "source" not in item or item["source"] in (None, ""):
            raise ValueError(f"Camera {name!r} must have a non-empty 'source'")
        if "confidence" in item and not 0 < float(item["confidence"]) <= 1:
            raise ValueError(f"Camera {name!r} confidence must be >0 and <=1")
        if "interval" in item and float(item["interval"]) <= 0:
            raise ValueError(f"Camera {name!r} interval must be >0")
        if "frame_mode" in item and item["frame_mode"] is not None:
            fm = str(item["frame_mode"]).strip().lower()
            if fm not in {"auto", "resize", "tile"}:
                raise ValueError(f"Camera {name!r} frame_mode must be one of: auto, resize, tile")
        if "auto_max" in item and item["auto_max"] is not None and int(item["auto_max"]) < 0:
            raise ValueError(f"Camera {name!r} auto_max must be >=0")
        for list_key in ("classes", "exclude"):
            if list_key in item and item[list_key] is not None and not isinstance(item[list_key], list):
                raise ValueError(f"Camera {name!r} {list_key} must be a YAML list")

        tl = item.get("timelapse")
        if tl is not None:
            if not isinstance(tl, dict):
                raise ValueError(f"Camera {name!r} timelapse must be a mapping")
            if "interval_seconds" in tl:
                interval = float(tl["interval_seconds"])
                if not 2.0 <= interval <= 86400.0:
                    raise ValueError(f"Camera {name!r} timelapse.interval_seconds must be between 2 and 86400")
            if "jpeg_quality" in tl and not 1 <= int(tl["jpeg_quality"]) <= 100:
                raise ValueError(f"Camera {name!r} timelapse.jpeg_quality must be 1..100")

        jf = item.get("junk_filter")
        if jf is not None:
            if not isinstance(jf, dict):
                raise ValueError(f"Camera {name!r} junk_filter must be a mapping")
            if "min_resolution" in jf and int(jf["min_resolution"]) < 16:
                raise ValueError(f"Camera {name!r} junk_filter.min_resolution must be >= 16")
            if "log_interval_seconds" in jf and float(jf["log_interval_seconds"]) < 1:
                raise ValueError(f"Camera {name!r} junk_filter.log_interval_seconds must be >= 1")

    global_jf = cfg.get("junk_filter", {})
    if not isinstance(global_jf, dict):
        raise ValueError("'junk_filter' must be a YAML mapping")
    if "min_resolution" in global_jf and int(global_jf["min_resolution"]) < 16:
        raise ValueError("junk_filter.min_resolution must be >= 16")
    if "log_interval_seconds" in global_jf and float(global_jf["log_interval_seconds"]) < 1:
        raise ValueError("junk_filter.log_interval_seconds must be >= 1")

    detection = cfg.get("detection", {})
    for list_key in ("classes", "exclude"):
        if list_key in detection and detection[list_key] is not None and not isinstance(detection[list_key], list):
            raise ValueError(f"detection.{list_key} must be a YAML list")
    if not 0 < float(detection.get("confidence", 0.4)) <= 1:
        raise ValueError("detection.confidence must be >0 and <=1")
    if not 0 < float(detection.get("confidence_floor", 0.25)) <= 1:
        raise ValueError("detection.confidence_floor must be >0 and <=1")
    if float(detection.get("interval", 1.0)) <= 0:
        raise ValueError("detection.interval must be >0")
    if int(detection.get("imgsz", 640)) <= 0:
        raise ValueError("detection.imgsz must be >0")
    if "frame_mode" in detection and detection["frame_mode"] is not None:
        dfm = str(detection["frame_mode"]).strip().lower()
        if dfm not in {"auto", "resize", "tile"}:
            raise ValueError("detection.frame_mode must be one of: auto, resize, tile")
    if "auto_max" in detection and detection["auto_max"] is not None and int(detection["auto_max"]) < 0:
        raise ValueError("detection.auto_max must be >=0")
    overlap = int(detection.get("tile_overlap", 128))
    tile = int(detection.get("tile_size", 640))
    if tile > 0 and not 0 <= overlap < tile:
        raise ValueError("detection.tile_overlap must be >=0 and smaller than tile_size")

    tracking = cfg.get("tracking", {})
    if not isinstance(tracking, dict):
        raise ValueError("'tracking' must be a YAML mapping")
    for key, lo, hi in (
        ("activation_threshold", 0.0, 1.0),
        ("minimum_iou_threshold", 0.0, 1.0),
        ("high_conf_det_threshold", 0.0, 1.0),
    ):
        if key in tracking and not (lo <= float(tracking[key]) <= hi):
            raise ValueError(f"tracking.{key} must be between {lo} and {hi}")
    if "minimum_consecutive_frames" in tracking and int(tracking["minimum_consecutive_frames"]) < 1:
        raise ValueError("tracking.minimum_consecutive_frames must be >= 1")
    if "lost_track_buffer" in tracking and int(tracking["lost_track_buffer"]) < 1:
        raise ValueError("tracking.lost_track_buffer must be >= 1")

    recording = cfg.get("recording", {})
    if float(recording.get("fps", 15)) <= 0:
        raise ValueError("recording.fps must be >0")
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
    if float(recording.get("prebuffer_seconds", 8)) < 0:
        raise ValueError("recording.prebuffer_seconds must be >=0")
    if float(recording.get("prebuffer_max_mb", 128)) < 0:
        raise ValueError("recording.prebuffer_max_mb must be >=0")
    if float(recording.get("post_event_seconds", 15)) < 0:
        raise ValueError("recording.post_event_seconds must be >=0")
    if float(recording.get("max_event_seconds", 3600)) < 0:
        raise ValueError("recording.max_event_seconds must be >=0")

    tracks = cfg.get("tracks", {})
    if not isinstance(tracks, dict):
        raise ValueError("'tracks' must be a YAML mapping")
    if float(tracks.get("expiry_seconds", 15)) <= 0:
        raise ValueError("tracks.expiry_seconds must be >0")
    if float(tracks.get("min_duration_seconds", 0)) < 0:
        raise ValueError("tracks.min_duration_seconds must be >=0")

    timelapse = cfg.get("timelapse", {})
    if not isinstance(timelapse, dict):
        raise ValueError("'timelapse' must be a YAML mapping")
    if "interval_seconds" in timelapse and not 2.0 <= float(timelapse["interval_seconds"]) <= 86400.0:
        raise ValueError("timelapse.interval_seconds must be between 2 and 86400")
    if "jpeg_quality" in timelapse and not 1 <= int(timelapse["jpeg_quality"]) <= 100:
        raise ValueError("timelapse.jpeg_quality must be 1..100")
    if "min_free_disk_gb" in timelapse and float(timelapse["min_free_disk_gb"]) < 0:
        raise ValueError("timelapse.min_free_disk_gb must be >=0")

    if "snapshots" in cfg and cfg["snapshots"] is not None:
        scfg = cfg["snapshots"]
        if not isinstance(scfg, dict):
            raise ValueError("'snapshots' must be a YAML mapping")
        if "mode" in scfg and str(scfg["mode"]).strip().lower() not in {"crop", "full"}:
            raise ValueError("snapshots.mode must be 'crop' or 'full'")
        if "crop_padding" in scfg and float(scfg["crop_padding"]) < 0.0:
            raise ValueError("snapshots.crop_padding must be >= 0.0")
        if "min_confidence" in scfg and not 0.0 <= float(scfg["min_confidence"]) <= 1.0:
            raise ValueError("snapshots.min_confidence must be between 0.0 and 1.0")
        if "jpeg_quality" in scfg and not 1 <= int(scfg["jpeg_quality"]) <= 100:
            raise ValueError("snapshots.jpeg_quality must be 1..100")

    storage = cfg.get("storage", {})
    trigger = float(storage.get("cleanup_trigger_percent", 95))
    target = float(storage.get("cleanup_target_percent", 85))
    if not 0 < target < trigger <= 100:
        raise ValueError("Storage cleanup_target_percent must be below trigger and trigger <=100")
    if float(storage.get("max_size_gb", 100)) < 0:
        raise ValueError("storage.max_size_gb must be >=0")
    if float(storage.get("minimum_free_disk_gb", 10)) < 0:
        raise ValueError("storage.minimum_free_disk_gb must be >=0")

    health = cfg.get("health", {})
    if float(health.get("model_load_timeout_seconds", 180)) <= 0:
        raise ValueError("health.model_load_timeout_seconds must be >0")
    if float(health.get("inference_timeout_seconds", 90)) <= 0:
        raise ValueError("health.inference_timeout_seconds must be >0")
    if float(health.get("camera_frame_timeout_seconds", 45)) <= 0:
        raise ValueError("health.camera_frame_timeout_seconds must be >0")


def sd_notify(message: str) -> None:
    """Best-effort systemd notification; no-op outside a Type=notify service."""
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return
    import socket
    if address.startswith("@"):
        address = "\0" + address[1:]
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sock.connect(address)
        sock.sendall(message.encode("utf-8"))
    except OSError:
        LOG.debug("systemd notify unavailable", exc_info=True)
    finally:
        sock.close()


def put_latest(target: mp.Queue, item: Any) -> Any | None:
    """Bounded latest-value queue: discard oldest item if full and return evicted item."""
    evicted = None
    try:
        target.put_nowait(item)
        return None
    except (queue.Full, ValueError, OSError):
        pass
    try:
        evicted = target.get_nowait()
    except (queue.Empty, ValueError, OSError):
        pass
    try:
        target.put_nowait(item)
    except (queue.Full, ValueError, OSError):
        pass
    return evicted


def close_mp_queue(q: Any, timeout_sec: float = 1.0) -> None:
    """Safely close and detach a multiprocessing queue without hanging shutdown."""
    if q is None:
        return

    def _drain_bounded() -> None:
        for _ in range(128):
            try:
                q.get_nowait()
            except Exception:
                break

    def _detach_and_close() -> None:
        try:
            q.cancel_join_thread()
        except Exception:
            pass
        try:
            q.close()
        except Exception:
            pass

    t_drain = threading.Thread(target=_drain_bounded, daemon=True)
    t_drain.start()
    t_drain.join(timeout=min(0.25, timeout_sec))

    t_close = threading.Thread(target=_detach_and_close, daemon=True)
    t_close.start()
    t_close.join(timeout=max(0.2, timeout_sec))


def force_kill_tree(proc: mp.Process | None) -> None:
    """Kill a process and all its descendants, bypassing graceful shutdown."""
    if proc is None:
        return
    pid = proc.pid
    alive = False
    try:
        alive = bool(proc.is_alive())
    except Exception:
        alive = False
    if not alive and pid is None:
        return

    if sys.platform.startswith("win") and pid is not None:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
        except Exception:
            LOG.debug("taskkill failed for pid %s", pid, exc_info=True)
    elif pid is not None:
        try:
            pgid = os.getpgid(pid)
            if pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGKILL)
            elif hasattr(proc, "kill"):
                proc.kill()
        except (ProcessLookupError, PermissionError, OSError):
            try:
                if hasattr(proc, "kill"):
                    proc.kill()
            except Exception:
                pass
    try:
        proc.join(timeout=1.0)
    except Exception:
        pass


def terminate_process(
    proc: mp.Process | None,
    stop_ev: Any = None,
    grace_sec: float = 2.0,
    force_immediately: bool = False,
) -> None:
    """Stop a child process cleanly with bounded waits and SIGKILL fallback."""
    if proc is None:
        return
    if stop_ev is not None:
        try:
            stop_ev.set()
        except Exception:
            pass

    try:
        if force_immediately:
            force_kill_tree(proc)
            return

        if proc.is_alive():
            proc.join(timeout=max(0.2, float(grace_sec)))
        if proc.is_alive():
            if sys.platform.startswith("win"):
                force_kill_tree(proc)
                return
            try:
                proc.terminate()
            except Exception:
                pass
            proc.join(timeout=1.5)
        if proc.is_alive():
            force_kill_tree(proc)
    except Exception:
        LOG.debug("Error terminating child process", exc_info=True)


class HttpMjpegStream:
    """Lightweight HTTP MJPEG / multipart stream reader for endpoints like :81/stream."""

    def __init__(self, url: str, open_timeout_sec: float = 10.0, read_timeout_sec: float = 10.0) -> None:
        self.url = url
        self.open_timeout_sec = max(1.0, open_timeout_sec)
        self.read_timeout_sec = max(1.0, read_timeout_sec)
        self._resp = None
        self._buf = bytearray()
        self._opened = False

    def open(self) -> bool:
        import urllib.request

        self.release()
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": f"BipodLive/{VERSION}", "Accept": "multipart/x-mixed-replace, image/jpeg, */*"},
        )
        try:
            self._resp = urllib.request.urlopen(req, timeout=self.open_timeout_sec)
            try:
                if hasattr(self._resp, "fp") and hasattr(self._resp.fp, "raw") and hasattr(self._resp.fp.raw, "_sock"):
                    sock = self._resp.fp.raw._sock
                    if sock is not None:
                        sock.settimeout(self.read_timeout_sec)
            except Exception:
                pass
            self._buf.clear()
            self._opened = True
            return True
        except Exception:
            self.release()
            return False

    def isOpened(self) -> bool:
        return self._opened and self._resp is not None

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.isOpened():
            return False, None
        soi = b"\xff\xd8"
        eoi = b"\xff\xd9"
        try:
            while True:
                start = self._buf.find(soi)
                if start != -1:
                    end = self._buf.find(eoi, start + 2)
                    if end != -1:
                        mv = memoryview(self._buf)[start : end + 2]
                        arr = np.frombuffer(mv, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        del arr
                        mv.release()
                        del mv
                        del self._buf[: end + 2]
                        if frame is not None and frame.size > 0:
                            return True, frame
                        continue
                    elif start > 0:
                        del self._buf[:start]

                chunk = self._resp.read(4096)
                if not chunk:
                    self.release()
                    return False, None
                self._buf.extend(chunk)
                if len(self._buf) > 4_000_000:
                    soi_last = self._buf.rfind(soi)
                    if soi_last > 0:
                        del self._buf[:soi_last]
                    else:
                        del self._buf[:-65536]
        except Exception:
            self.release()
            return False, None

    def release(self) -> None:
        self._opened = False
        try:
            self._buf.clear()
        except BufferError:
            self._buf = bytearray()
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None


def _ignore_worker_sigint() -> None:
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass


def _isolate_process_group() -> None:
    """Detach child from parent PGID on POSIX so os.killpg only targets this worker tree."""
    if not sys.platform.startswith("win"):
        try:
            os.setpgrp()
        except OSError:
            LOG.debug("Could not set process group for child worker", exc_info=True)


def camera_process(
    name: str,
    source: Any,
    cfg: dict[str, Any],
    initial_generation: int,
    stop_event: Any,
    output: mp.Queue,
    status: mp.Queue,
) -> None:
    """Isolated camera capture/reconnect loop with optional junk-frame prefilter."""
    _ignore_worker_sigint()
    _isolate_process_group()
    logging.basicConfig(
        level=getattr(logging, str(cfg.get("logging", {}).get("level", "INFO")).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(processName)s %(message)s",
    )
    # Camera worker does resize/cvtColor/decode; give it 2 threads on a
    # quad-A55. Inference stays at 1 (NPU-bound). Tunable via capture.cv_threads.
    cv2.setNumThreads(max(1, int(cfg.get("capture", {}).get("cv_threads", 2))))
    capture_cfg = cfg.get("capture", {})
    reconnect = cfg.get("reconnection", {})
    initial = max(0.2, float(reconnect.get("initial_delay", 1.0)))
    maximum = max(initial, float(reconnect.get("maximum_delay", 30.0)))
    multiplier = max(1.1, float(reconnect.get("backoff_multiplier", 2.0)))
    max_failed = max(1, int(reconnect.get("maximum_failed_reads", 5)))
    frozen_timeout = max(0.0, float(reconnect.get("frozen_frame_timeout", 0.0)))
    stable_reset = max(5.0, float(reconnect.get("stable_connection_reset", 60.0)))
    reconnect_enabled = bool(reconnect.get("enabled", True))

    global_jf = cfg.get("junk_filter", {}) if isinstance(cfg.get("junk_filter"), dict) else {}
    cam_jf = cfg.get("cameras", {}).get(name, {}).get("junk_filter")
    cam_jf = cam_jf if isinstance(cam_jf, dict) else {}
    junk_enabled = bool(cam_jf.get("enabled", global_jf.get("enabled", True)))
    junk_min_resolution = int(cam_jf.get("min_resolution", global_jf.get("min_resolution", 120)))
    junk_log_interval = max(1.0, float(cam_jf.get("log_interval_seconds", global_jf.get("log_interval_seconds", 60.0))))

    delay = initial
    generation = int(initial_generation)
    sequence = 0
    cap = None
    junk_counts: dict[str, int] = {}
    last_junk_log = time.monotonic()

    try:
        while not stop_event.is_set():
            if cap is None:
                put_latest(status, (name, generation, "connecting", ""))
                src_str = str(source).strip()
                src_lower = src_str.lower()
                is_http = src_lower.startswith(("http://", "https://"))
                is_rtsp = src_lower.startswith(("rtsp://", "rtsps://"))
                open_timeout_sec = max(1.0, float(capture_cfg.get("open_timeout_ms", 10000)) / 1000.0)
                read_timeout_sec = max(1.0, float(capture_cfg.get("read_timeout_ms", 10000)) / 1000.0)

                cap = None
                if not is_http:
                    backend = cv2.CAP_FFMPEG if is_rtsp else cv2.CAP_ANY
                    vcap = cv2.VideoCapture()
                    opened = False
                    try:
                        opened = bool(
                            vcap.open(
                                source,
                                backend,
                                [
                                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                                    int(capture_cfg.get("open_timeout_ms", 10000)),
                                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                                    int(capture_cfg.get("read_timeout_ms", 10000)),
                                    cv2.CAP_PROP_BUFFERSIZE,
                                    2,
                                ],
                            )
                        )
                    except (TypeError, cv2.error):
                        opened = False

                    if not opened:
                        try:
                            opened = bool(vcap.open(source, backend))
                            if opened:
                                try:
                                    vcap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
                                except Exception:
                                    pass
                        except Exception:
                            opened = False

                    if opened and vcap.isOpened():
                        cap = vcap
                    else:
                        try:
                            vcap.release()
                        except Exception:
                            pass

                if cap is None and is_http:
                    mjpeg = HttpMjpegStream(src_str, open_timeout_sec=open_timeout_sec, read_timeout_sec=read_timeout_sec)
                    if mjpeg.open() and mjpeg.isOpened():
                        cap = mjpeg
                    else:
                        mjpeg.release()

                if cap is None or not cap.isOpened():
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                    cap = None
                    put_latest(status, (name, generation, "disconnected", "open failed"))
                    if not reconnect_enabled:
                        put_latest(status, (name, generation, "disabled", "automatic reconnection disabled"))
                        stop_event.wait()
                        break
                    if stop_event.wait(delay):
                        break
                    delay = min(maximum, delay * multiplier)
                    continue

                generation += 1
                failed = 0
                last_change = time.monotonic()
                last_sig = None
                connected_at = time.monotonic()
                put_latest(status, (name, generation, "connected", f"generation={generation}"))

            ok, frame = cap.read()
            now = time.monotonic()
            wall_now = time.time()
            if not ok or frame is None or frame.size == 0:
                failed += 1
                if failed < max_failed:
                    if stop_event.wait(0.05):
                        break
                    continue
                reason = "consecutive read failures"
            else:
                failed = 0
                reason = ""
                small_64: np.ndarray | None = None
                small_gray_64: np.ndarray | None = None
                if frozen_timeout > 0 or junk_enabled:
                    # INTER_NEAREST is ~5-10x faster than INTER_AREA for the
                    # 64x64 downsample and is statistically adequate for
                    # mean/std junk detection and the frozen-frame signature.
                    small_64 = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_NEAREST)
                    small_gray_64 = cv2.cvtColor(small_64, cv2.COLOR_BGR2GRAY)

                if frozen_timeout > 0 and small_gray_64 is not None:
                    signature = hash(small_gray_64[::2, ::2].tobytes())
                    if signature != last_sig:
                        last_sig, last_change = signature, now
                    elif now - last_change >= frozen_timeout:
                        reason = "frozen frame timeout"
                        ok = False

                if ok and junk_enabled:
                    junk_reason = is_junk_frame(
                        frame,
                        min_resolution=junk_min_resolution,
                        small_64=small_64,
                        small_gray_64=small_gray_64,
                    )
                    if junk_reason is not None:
                        junk_counts[junk_reason] = junk_counts.get(junk_reason, 0) + 1
                        if now - last_junk_log >= junk_log_interval:
                            total = sum(junk_counts.values())
                            detail = ", ".join(
                                f"{k}x{v}" for k, v in sorted(junk_counts.items(), key=lambda kv: -kv[1])
                            )
                            LOG.warning(
                                "Camera %s rejected %d junk frames in last %.0fs: %s",
                                name,
                                total,
                                now - last_junk_log,
                                detail,
                            )
                            junk_counts.clear()
                            last_junk_log = now
                        ok = False
                        reason = f"junk: {junk_reason}"

                if ok:
                    sequence += 1
                    put_latest(output, (name, generation, sequence, now, frame, wall_now))
                    if now - connected_at >= stable_reset:
                        delay = initial
                    continue

            put_latest(status, (name, generation, "disconnected", reason))
            try:
                cap.release()
            except Exception:
                pass
            cap = None
            if not reconnect_enabled:
                put_latest(status, (name, generation, "disabled", "automatic reconnection disabled"))
                stop_event.wait()
                break
            if stop_event.wait(delay):
                break
            delay = min(maximum, delay * multiplier)
    except BaseException as exc:
        put_latest(status, (name, generation, "worker_error", repr(exc)))
        LOG.exception("Camera process %s failed", name)
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        put_latest(status, (name, generation, "stopped", ""))


VALID_FRAME_MODES = {"auto", "resize", "tile"}


def _normalize_frame_mode(raw: Any, default: str = "auto") -> str:
    val = str(raw if raw is not None else default).strip().lower()
    return val if val in VALID_FRAME_MODES else default


def _resolve_target_infer_size(imgsz: int, tile_size: int) -> int:
    """Resolve configured target inference size, prioritizing YAML tile_size when set."""
    t_sz = int(tile_size) if tile_size is not None else 0
    i_sz = int(imgsz) if imgsz is not None else 0
    chosen = t_sz if t_sz > 0 else i_sz
    return max(32, chosen) if chosen > 0 else 640


_TILE_GEOM_CACHE: dict[tuple[int, int, int, int, int], list[tuple[int, int, int, int, float, float, bool]]] = {}


def _make_tile_geometry(
    work_h: int, work_w: int, tile_size: int, overlap: int, target_sz: int,
) -> list[tuple[int, int, int, int, float, float, bool]]:
    """Return cached (ox, oy, th, tw, tsx_ratio, tsy_ratio, needs_resize) tuples."""
    key = (int(work_h), int(work_w), int(tile_size), int(overlap), int(target_sz))
    cached = _TILE_GEOM_CACHE.get(key)
    if cached is not None:
        return cached

    out: list[tuple[int, int, int, int, float, float, bool]] = []
    step = max(1, int(tile_size) - int(overlap))
    h, w = int(work_h), int(work_w)
    ts = int(tile_size)

    if ts <= 0 or (h <= ts and w <= ts):
        out.append((0, 0, h, w, 1.0, 1.0, h != target_sz or w != target_sz))
        _TILE_GEOM_CACHE[key] = out
        return out

    ys = list(range(0, max(1, h - ts + 1), step))
    xs = list(range(0, max(1, w - ts + 1), step))
    if not ys or ys[-1] != max(0, h - ts):
        ys.append(max(0, h - ts))
    if not xs or xs[-1] != max(0, w - ts):
        xs.append(max(0, w - ts))

    for y in ys:
        for x in xs:
            th = min(h, y + ts) - y
            tw = min(w, x + ts) - x
            needs_resize = th != target_sz or tw != target_sz
            tsx = float(tw) / float(target_sz)
            tsy = float(th) / float(target_sz)
            out.append((x, y, th, tw, tsx, tsy, needs_resize))

    _TILE_GEOM_CACHE[key] = out
    return out


def _prepare_inference_batches(
    frame: np.ndarray,
    frame_mode: str,
    imgsz: int,
    tile_size: int,
    tile_overlap: int,
    auto_max: int = 0,
    target_sz: int = 0,
) -> list[tuple[int, int, float, float, np.ndarray]]:
    """Return `(ox, oy, scale_x, scale_y, img_bgr)` batches for `detector.predict_bgr`."""
    orig_h, orig_w = frame.shape[:2]
    mode = _normalize_frame_mode(frame_mode, "auto")
    target_sz = int(target_sz) if target_sz and int(target_sz) > 0 else _resolve_target_infer_size(imgsz, tile_size)
    t_size = int(tile_size) if int(tile_size) > 0 else target_sz
    t_overlap = max(0, int(tile_overlap))
    max_dim_cap = max(0, int(auto_max))

    work_frame = frame
    cap_scale_x = 1.0
    cap_scale_y = 1.0

    if mode == "auto" and max_dim_cap > 0:
        largest = max(orig_w, orig_h)
        if largest > max_dim_cap:
            ratio = float(max_dim_cap) / float(largest)
            capped_w = max(32, int(round(orig_w * ratio)))
            capped_h = max(32, int(round(orig_h * ratio)))
            work_frame = cv2.resize(frame, (capped_w, capped_h), interpolation=cv2.INTER_AREA)
            cap_scale_x = float(orig_w) / float(capped_w)
            cap_scale_y = float(orig_h) / float(capped_h)

    wh, ww = work_frame.shape[:2]

    if mode == "tile":
        use_tile = t_size > 0
    elif mode == "resize":
        use_tile = False
    else:
        use_tile = t_size > 0 and (wh > t_size or ww > t_size)

    if use_tile:
        geom = _make_tile_geometry(wh, ww, t_size, t_overlap, target_sz)
        out_batches: list[tuple[int, int, float, float, np.ndarray]] = []
        for ox, oy, th, tw, tsx_ratio, tsy_ratio, needs_resize in geom:
            tile = work_frame[oy : oy + th, ox : ox + tw]
            if needs_resize:
                interp = cv2.INTER_AREA if (target_sz < tw or target_sz < th) else cv2.INTER_LINEAR
                tile_resized = cv2.resize(tile, (target_sz, target_sz), interpolation=interp)
                tsx = tsx_ratio * cap_scale_x
                tsy = tsy_ratio * cap_scale_y
                out_batches.append((ox, oy, tsx, tsy, tile_resized))
            else:
                out_batches.append((ox, oy, cap_scale_x, cap_scale_y, tile))
        return out_batches

    if wh == target_sz and ww == target_sz:
        return [(0, 0, cap_scale_x, cap_scale_y, work_frame)]

    if mode == "resize" or (wh != target_sz or ww != target_sz):
        interp = cv2.INTER_AREA if (target_sz < ww or target_sz < wh) else cv2.INTER_LINEAR
        resized = cv2.resize(work_frame, (target_sz, target_sz), interpolation=interp)
        sx = (float(ww) / float(target_sz)) * cap_scale_x
        sy = (float(wh) / float(target_sz)) * cap_scale_y
        return [(0, 0, sx, sy, resized)]

    return [(0, 0, cap_scale_x, cap_scale_y, work_frame)]


def make_tiles(frame: np.ndarray, tile_size: int, overlap: int):
    h, w = frame.shape[:2]
    if tile_size <= 0 or (h <= tile_size and w <= tile_size):
        yield 0, 0, frame
        return
    step = max(1, tile_size - overlap)
    ys = list(range(0, max(1, h - tile_size + 1), step))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if not ys or ys[-1] != max(0, h - tile_size):
        ys.append(max(0, h - tile_size))
    if not xs or xs[-1] != max(0, w - tile_size):
        xs.append(max(0, w - tile_size))
    for y in ys:
        for x in xs:
            yield x, y, frame[y : min(h, y + tile_size), x : min(w, x + tile_size)]


class StationaryFilter:
    """Suppresses recurring triggers for parked vehicles in the same spot."""

    VEHICLE_CLASSES = {"car", "boat", "aeroplane", "airplane", "motorbike", "motorcycle", "scooter", "bicycle"}

    def __init__(
        self,
        iou_thresh: float = 0.75,
        min_move_ratio: float = 0.06,
        anchor_ttl_sec: float = 120.0,
        hold_sec: float = 8.0,
    ) -> None:
        self.iou_thresh = float(iou_thresh)
        self.min_move_ratio = float(min_move_ratio)
        self.anchor_ttl_sec = float(anchor_ttl_sec)
        self.hold_sec = float(hold_sec)
        self.anchors: dict[str, list[dict[str, Any]]] = {}
        self.track_history: dict[tuple[str, int], dict[str, Any]] = {}
        self._min_move_px_cache: dict[tuple[str, int], float] = {}
        self._last_prune_ts: float = 0.0

    @staticmethod
    def _iou(box_a, box_b) -> float:
        x1 = max(float(box_a[0]), float(box_b[0]))
        y1 = max(float(box_a[1]), float(box_b[1]))
        x2 = min(float(box_a[2]), float(box_b[2]))
        y2 = min(float(box_a[3]), float(box_b[3]))
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
        area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
        return inter / max(1e-6, area_a + area_b - inter)

    def _prune_stale_tracks(self, now_ts: float) -> None:
        if (now_ts - self._last_prune_ts) < 10.0:
            return
        self._last_prune_ts = now_ts
        max_age = max(self.anchor_ttl_sec, self.hold_sec * 4.0, 30.0)
        stale_keys = [
            k for k, st in self.track_history.items()
            if (now_ts - float(st.get("last_seen", st.get("first_seen", now_ts)))) > max_age
        ]
        for k in stale_keys:
            self.track_history.pop(k, None)

    def should_trigger(
        self,
        cam_name: str,
        track_id: int,
        class_name: str,
        xyxy,
        frame_width: int,
        now_ts: float,
    ) -> bool:
        cls_norm = str(class_name).lower()
        if cls_norm not in self.VEHICLE_CLASSES:
            return True

        self._prune_stale_tracks(now_ts)

        cam_anchors = self.anchors.setdefault(cam_name, [])
        if cam_anchors:
            cam_anchors[:] = [a for a in cam_anchors if (now_ts - a["last_seen"]) < self.anchor_ttl_sec]

        for anchor in cam_anchors:
            if anchor["cls"] == cls_norm and self._iou(xyxy, anchor["xyxy"]) >= self.iou_thresh:
                anchor["last_seen"] = now_ts
                return False

        key = (cam_name, int(track_id))
        state = self.track_history.get(key)
        if state is None:
            self.track_history[key] = {
                "start_xyxy": np.asarray(xyxy, dtype=np.float32).copy(),
                "confirmed_moving": False,
                "anchored": False,
                "first_seen": now_ts,
                "last_seen": now_ts,
            }
            return False

        state["last_seen"] = now_ts
        if state["confirmed_moving"]:
            return True

        start_cx = 0.5 * (float(state["start_xyxy"][0]) + float(state["start_xyxy"][2]))
        curr_cx = 0.5 * (float(xyxy[0]) + float(xyxy[2]))
        start_cy = 0.5 * (float(state["start_xyxy"][1]) + float(state["start_xyxy"][3]))
        curr_cy = 0.5 * (float(xyxy[1]) + float(xyxy[3]))

        dist = ((curr_cx - start_cx) ** 2 + (curr_cy - start_cy) ** 2) ** 0.5
        _min_move_key = (cam_name, int(frame_width))
        _min_move_px = self._min_move_px_cache.get(_min_move_key)
        if _min_move_px is None:
            _min_move_px = max(1, int(frame_width)) * self.min_move_ratio
            self._min_move_px_cache[_min_move_key] = _min_move_px
        if dist >= _min_move_px:
            state["confirmed_moving"] = True
            return True

        if (
            not state.get("anchored")
            and (now_ts - state["first_seen"]) > self.hold_sec
            and self._iou(xyxy, state["start_xyxy"]) >= self.iou_thresh
        ):
            state["anchored"] = True
            cam_anchors.append({
                "cls": cls_norm,
                "xyxy": np.asarray(xyxy, dtype=np.float32).copy(),
                "last_seen": now_ts,
            })

        return False


def _normalize_class_tokens(values: Any) -> set[str]:
    if not values:
        return set()
    return {str(v).strip().lower() for v in values if str(v).strip()}


_CLASS_TOKEN_CACHE: dict[int, frozenset[str]] = {}
_POLICY_TOKEN_CACHE: dict[tuple, frozenset[str]] = {}


def _cached_class_tokens(cid: int, id_to_name: dict[int, str]) -> frozenset[str]:
    """Return the frozen token set for a class id, cached across frames."""
    tokens = _CLASS_TOKEN_CACHE.get(cid)
    if tokens is not None:
        return tokens
    cid_tok = str(int(cid)).strip().lower()
    name_tok = str(id_to_name.get(int(cid), "")).strip().lower()
    tokens = frozenset(t for t in (cid_tok, name_tok) if t)
    _CLASS_TOKEN_CACHE[cid] = tokens
    return tokens


def _cached_policy_tokens(raw: Any) -> frozenset[str]:
    """Return the frozen token set for a policy list, cached across frames."""
    if not raw:
        return frozenset()
    key = tuple(str(v) for v in raw)
    cached = _POLICY_TOKEN_CACHE.get(key)
    if cached is not None:
        return cached
    frozen = frozenset(_normalize_class_tokens(raw))
    _POLICY_TOKEN_CACHE[key] = frozen
    return frozen


def _filter_detections_by_policy(
    det: Any,
    id_to_name: dict[int, str],
    global_allow: Any = None,
    cam_allow: Any = None,
    has_cam_allow: bool = False,
    global_exclude: Any = None,
    cam_exclude: Any = None,
) -> Any:
    """Filter detections: cam_exclude > global_allow; cam_allow > global_exclude."""
    if len(det) == 0:
        return det

    g_allow = _cached_policy_tokens(global_allow)
    c_allow = _cached_policy_tokens(cam_allow)
    g_excl = _cached_policy_tokens(global_exclude)
    c_excl = _cached_policy_tokens(cam_exclude)

    keep_flags: list[bool] = []
    for cid in det.class_id:
        tokens = _cached_class_tokens(int(cid), id_to_name)

        if tokens & c_excl:
            keep_flags.append(False)
            continue

        if has_cam_allow:
            keep_flags.append(bool(tokens & c_allow))
            continue

        if g_allow:
            if not (tokens & g_allow):
                keep_flags.append(False)
                continue
            keep_flags.append(not bool(tokens & g_excl))
            continue

        keep_flags.append(not bool(tokens & g_excl))

    return det[np.asarray(keep_flags, dtype=bool)]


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
                try:
                    __import__(mod)
                    choice = name
                    break
                except ImportError:
                    continue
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


def _build_camera_runtime_configs(
    det_cfg: dict[str, Any],
    cam_overrides: dict[str, dict[str, Any]],
    cam_names: list[str],
    default_tile_size: int,
) -> dict[str, dict[str, Any]]:
    """Precompute per-camera detection parameters once per inference process."""
    default_frame_mode = _normalize_frame_mode(det_cfg.get("frame_mode"), "auto")
    default_auto_max = max(0, int(det_cfg.get("auto_max", 0) or 0))
    default_imgsz = int(det_cfg.get("imgsz", 0) or 0)
    global_allow_raw = det_cfg.get("classes") or []
    global_exclude_raw = (
        det_cfg.get("exclude")
        if det_cfg.get("exclude") is not None
        else (det_cfg.get("exclude_classes") or [])
    )
    conf_floor = float(det_cfg.get("confidence_floor", 0.25))
    out: dict[str, dict[str, Any]] = {}
    for cname in cam_names:
        cd = cam_overrides.get(cname, {}) or {}
        has_cam_allow = "classes" in cd and cd.get("classes") is not None
        tile_raw = cd.get("tile_size", default_tile_size)
        tile_size = int(tile_raw) if tile_raw is not None else 0
        imgsz = int(cd.get("imgsz", default_imgsz) or 0)
        out[cname] = {
            "conf_thresh": max(
                conf_floor,
                float(cd.get("confidence", det_cfg.get("confidence", 0.4))),
            ),
            "frame_mode": _normalize_frame_mode(cd.get("frame_mode"), default_frame_mode),
            "auto_max": max(0, int(cd.get("auto_max", default_auto_max) or 0)),
            "imgsz": imgsz,
            "tile_size": tile_size,
            "tile_overlap": int(cd.get("tile_overlap", det_cfg.get("tile_overlap", 128))),
            "effective_target_sz": _resolve_target_infer_size(imgsz, tile_size),
            "has_cam_allow": has_cam_allow,
            "cam_allow_raw": (cd.get("classes") or []) if has_cam_allow else [],
            "global_allow_raw": global_allow_raw,
            "global_exclude_raw": global_exclude_raw,
            "cam_exclude_raw": (
                cd.get("exclude")
                if cd.get("exclude") is not None
                else (cd.get("exclude_classes") or [])
            ),
        }
    return out


def inference_process(
    model_path: str,
    device: str | None,
    det_cfg: dict[str, Any],
    track_cfg: dict[str, Any],
    cam_overrides: dict[str, dict[str, Any]],
    input_queues: dict[str, mp.Queue],
    output_queue: mp.Queue,
    stop_event: Any,
) -> None:
    """Single killable inference process sharing one backend detector across all cameras."""
    _ignore_worker_sigint()
    logging.basicConfig(
        level=getattr(logging, str(det_cfg.get("log_level", "INFO")).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(processName)s %(message)s",
    )
    cv2.setNumThreads(1)
    detector = None
    try:
        import supervision as sv
        import supervision.detection.utils as sv_det_utils

        if not hasattr(sv_det_utils, "box_iou_batch"):
            _box_iou_fn = None
            for _mod_name in (
                "supervision.detection.utils.iou_and_nms",
                "supervision.detection.utils.converters",
                "supervision.detection.core",
            ):
                try:
                    _mod = __import__(_mod_name, fromlist=["box_iou_batch"])
                    if hasattr(_mod, "box_iou_batch"):
                        _box_iou_fn = getattr(_mod, "box_iou_batch")
                        break
                except ImportError:
                    continue

            if _box_iou_fn is None:
                def _box_iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
                    a = np.asarray(boxes_a, dtype=np.float32)
                    b = np.asarray(boxes_b, dtype=np.float32)
                    if a.size == 0 or b.size == 0:
                        return np.zeros((len(a), len(b)), dtype=np.float32)
                    tl = np.maximum(a[:, None, :2], b[None, :, :2])
                    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
                    wh = np.clip(br - tl, 0.0, None)
                    inter = wh[:, :, 0] * wh[:, :, 1]
                    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
                    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
                    union = np.clip(area_a[:, None] + area_b[None, :] - inter, 1e-6, None)
                    return inter / union
                _box_iou_fn = _box_iou_batch

            sv_det_utils.box_iou_batch = _box_iou_fn

        _ByteTrackTracker = None
        for _mod_path, _attr in (
            ("trackers", "ByteTrackTracker"),
            ("trackers.core.bytetrack.tracker", "ByteTrackTracker"),
            ("trackers.bytetrack", "ByteTrackTracker"),
        ):
            try:
                _m = __import__(_mod_path, fromlist=[_attr])
                if hasattr(_m, _attr):
                    _ByteTrackTracker = getattr(_m, _attr)
                    break
            except ImportError:
                continue

        if _ByteTrackTracker is None:
            class _SvByteTrackAdapter:
                def __init__(
                    self,
                    lost_track_buffer: int = 30,
                    frame_rate: int = 15,
                    track_activation_threshold: float = 0.5,
                    minimum_consecutive_frames: int = 2,
                    minimum_iou_threshold: float = 0.1,
                    high_conf_det_threshold: float = 0.5,
                ) -> None:
                    self._tracker = sv.ByteTrack(
                        track_activation_threshold=track_activation_threshold,
                        lost_track_buffer=lost_track_buffer,
                        frame_rate=frame_rate,
                        minimum_matching_threshold=minimum_iou_threshold,
                        minimum_consecutive_frames=minimum_consecutive_frames,
                    )

                def update(self, detections: sv.Detections) -> sv.Detections:
                    if hasattr(self._tracker, "update_with_detections"):
                        return self._tracker.update_with_detections(detections)
                    return self._tracker.update(detections)

            _ByteTrackTracker = _SvByteTrackAdapter

        backend_choice = str(det_cfg.get("backend", "auto"))
        default_tile_size = int(det_cfg.get("tile_size", 640))
        detector = _build_live_backend(
            backend_choice=backend_choice,
            model_path=model_path,
            device=device,
            tile_size=default_tile_size,
        )
        put_latest(output_queue, (READY_SENTINEL, time.monotonic()))

        sv_cfg = det_cfg.get("stationary_vehicles", {}) if isinstance(det_cfg.get("stationary_vehicles"), dict) else {}
        stationary_enabled = bool(sv_cfg.get("enabled", True))
        stationary_filter = StationaryFilter(
            iou_thresh=float(sv_cfg.get("iou_threshold", 0.75)),
            min_move_ratio=float(sv_cfg.get("min_move_ratio", 0.06)),
            anchor_ttl_sec=float(sv_cfg.get("anchor_ttl_seconds", 120.0)),
            hold_sec=float(sv_cfg.get("hold_seconds", 8.0)),
        )

        trackers: dict[str, Any] = {}
        generations: dict[str, int] = {}
        id_to_name_persistent: dict[int, str] = {}
        last_heartbeat = time.monotonic()
        rr_names = list(input_queues.keys())
        rr_idx = 0
        cam_runtime = _build_camera_runtime_configs(
            det_cfg=det_cfg,
            cam_overrides=cam_overrides,
            cam_names=rr_names,
            default_tile_size=int(det_cfg.get("tile_size", 640)),
        )

        perf_interval_sec = max(
            0.0, float(det_cfg.get("performance_log_interval_sec", 60.0) or 0.0)
        )
        perf_stats: dict[str, dict[str, float]] = {}

        while not stop_event.is_set():
            packet = None
            if rr_names:
                n_cams = len(rr_names)
                for _ in range(n_cams):
                    cam_name = rr_names[rr_idx % n_cams]
                    rr_idx = (rr_idx + 1) % n_cams
                    iq = input_queues.get(cam_name)
                    if iq is None:
                        continue
                    try:
                        packet = iq.get_nowait()
                    except (queue.Empty, ValueError, OSError):
                        continue
                    # Drain to latest: if the queue backed up, drop superseded
                    # frames so inference always works on the freshest one.
                    while True:
                        try:
                            newer = iq.get_nowait()
                        except (queue.Empty, ValueError, OSError):
                            break
                        packet = newer
                    break

            if packet is None:
                now = time.monotonic()
                if now - last_heartbeat >= 5.0:
                    put_latest(output_queue, (HEARTBEAT_SENTINEL, now))
                    last_heartbeat = now
                stop_event.wait(0.02)
                continue

            name, generation, sequence, timestamp, frame = packet[:5]
            frame_started = time.perf_counter()
            cr = cam_runtime.get(name)
            if cr is None:
                cr = _build_camera_runtime_configs(
                    det_cfg, cam_overrides, [name], int(det_cfg.get("tile_size", 640))
                )[name]
                cam_runtime[name] = cr
            conf_thresh = cr["conf_thresh"]
            frame_mode = cr["frame_mode"]
            auto_max = cr["auto_max"]
            imgsz = cr["imgsz"]
            tile_size = cr["tile_size"]
            tile_overlap = cr["tile_overlap"]
            effective_target_sz = cr["effective_target_sz"]
            has_cam_allow = cr["has_cam_allow"]
            cam_allow_raw = cr["cam_allow_raw"]
            global_allow_raw = cr["global_allow_raw"]
            global_exclude_raw = cr["global_exclude_raw"]
            cam_exclude_raw = cr["cam_exclude_raw"]
            if hasattr(detector, "input_size") and int(getattr(detector, "input_size", 0) or 0) != effective_target_sz:
                try:
                    detector.input_size = effective_target_sz
                except Exception:
                    pass

            if generations.get(name) != generation:
                generations[name] = generation
                trackers[name] = _ByteTrackTracker(
                    lost_track_buffer=int(track_cfg.get("lost_track_buffer", 30)),
                    frame_rate=int(track_cfg.get("reference_fps", 15)),
                    track_activation_threshold=float(track_cfg.get("activation_threshold", 0.5)),
                    minimum_consecutive_frames=int(track_cfg.get("minimum_consecutive_frames", 2)),
                    minimum_iou_threshold=float(track_cfg.get("minimum_iou_threshold", 0.1)),
                    high_conf_det_threshold=float(track_cfg.get("high_conf_det_threshold", 0.5)),
                )

            box_chunks: list[np.ndarray] = []
            score_chunks: list[np.ndarray] = []
            cid_chunks: list[np.ndarray] = []
            name_chunks: list[np.ndarray] = []
            stage_started = time.perf_counter()
            batches = _prepare_inference_batches(
                frame=frame,
                frame_mode=frame_mode,
                imgsz=imgsz,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
                auto_max=auto_max,
                target_sz=effective_target_sz,
            )
            prepare_ms = (time.perf_counter() - stage_started) * 1000.0

            backend_ms = 0.0
            for ox, oy, sx, sy, batch_img in batches:
                backend_started = time.perf_counter()
                tile_det = detector.predict_bgr(batch_img, conf_thresh)
                backend_ms += (time.perf_counter() - backend_started) * 1000.0
                if tile_det is None or len(tile_det) == 0:
                    continue

                xy = np.asarray(tile_det.xyxy, dtype=np.float32).copy()
                if sx != 1.0 or sy != 1.0:
                    xy[:, [0, 2]] *= sx
                    xy[:, [1, 3]] *= sy
                if ox != 0 or oy != 0:
                    xy[:, [0, 2]] += ox
                    xy[:, [1, 3]] += oy
                confs = (
                    np.asarray(tile_det.confidence, dtype=np.float32)
                    if tile_det.confidence is not None
                    else np.ones(len(xy), dtype=np.float32)
                )
                cids = (
                    np.asarray(tile_det.class_id, dtype=int)
                    if tile_det.class_id is not None
                    else np.zeros(len(xy), dtype=int)
                )
                det_data = getattr(tile_det, "data", None) or {}
                raw_names = det_data.get("class_name")
                if raw_names is not None and len(raw_names) == len(xy):
                    names_arr = np.asarray([str(n) for n in raw_names], dtype=object)
                else:
                    names_arr = np.asarray([str(int(c)) for c in cids], dtype=object)

                box_chunks.append(xy)
                score_chunks.append(confs)
                cid_chunks.append(cids)
                name_chunks.append(names_arr)

            stage_started = time.perf_counter()
            id_to_name = id_to_name_persistent
            if box_chunks:
                all_boxes = box_chunks[0] if len(box_chunks) == 1 else np.vstack(box_chunks)
                all_scores = score_chunks[0] if len(score_chunks) == 1 else np.concatenate(score_chunks)
                all_cids = cid_chunks[0] if len(cid_chunks) == 1 else np.concatenate(cid_chunks)
                all_names = name_chunks[0] if len(name_chunks) == 1 else np.concatenate(name_chunks)

                if len(batches) > 1:
                    keep_idx: list[int] = []
                    nms_thresh = float(det_cfg.get("tile_nms_threshold", 0.5))
                    for cls in np.unique(all_cids):
                        inds = np.where(all_cids == cls)[0]
                        b_cls = all_boxes[inds]
                        rects = np.column_stack(
                            [b_cls[:, 0], b_cls[:, 1], b_cls[:, 2] - b_cls[:, 0], b_cls[:, 3] - b_cls[:, 1]]
                        ).tolist()
                        selected = cv2.dnn.NMSBoxes(rects, all_scores[inds].tolist(), 0.001, nms_thresh)
                        if selected is not None and len(selected):
                            keep_idx.extend(inds[np.asarray(selected).reshape(-1)].tolist())
                    if keep_idx:
                        keep_arr = np.asarray(keep_idx, dtype=int)
                        all_boxes = all_boxes[keep_arr]
                        all_scores = all_scores[keep_arr]
                        all_cids = all_cids[keep_arr]
                        all_names = all_names[keep_arr]
                    else:
                        all_boxes = np.empty((0, 4), dtype=np.float32)
                        all_scores = np.empty((0,), dtype=np.float32)
                        all_cids = np.empty((0,), dtype=int)
                        all_names = np.empty((0,), dtype=object)

                if len(all_boxes):
                    for cid_val, cname_val in zip(all_cids.tolist(), all_names.tolist()):
                        cid_int = int(cid_val)
                        cname_str = str(cname_val)
                        if id_to_name.get(cid_int) != cname_str:
                            id_to_name[cid_int] = cname_str
                    det = sv.Detections(
                        xyxy=all_boxes,
                        confidence=all_scores,
                        class_id=all_cids,
                        data={"class_name": all_names},
                    )
                else:
                    det = sv.Detections.empty()
            else:
                det = sv.Detections.empty()

            merge_nms_ms = (time.perf_counter() - stage_started) * 1000.0

            stage_started = time.perf_counter()
            has_policy = bool(
                has_cam_allow
                or (global_allow_raw and len(global_allow_raw))
                or (global_exclude_raw and len(global_exclude_raw))
                or (cam_exclude_raw and len(cam_exclude_raw))
            )
            if len(det) and has_policy:
                det = _filter_detections_by_policy(
                    det=det,
                    id_to_name=id_to_name,
                    global_allow=global_allow_raw,
                    cam_allow=cam_allow_raw,
                    has_cam_allow=has_cam_allow,
                    global_exclude=global_exclude_raw,
                    cam_exclude=cam_exclude_raw,
                )
            policy_ms = (time.perf_counter() - stage_started) * 1000.0

            stage_started = time.perf_counter()
            tracked = trackers[name].update(det)
            tracks_out: list[tuple[int, str]] = []
            trigger_classes_set: set[str] = set()
            trigger_count = 0
            max_confidence = 0.0
            track_details: list[tuple[int, str, float, list[float], bool]] = []

            if len(tracked):
                tracker_ids = getattr(tracked, "tracker_id", None)
                confs = getattr(tracked, "confidence", None)
                now_ts = time.monotonic()
                frame_w = frame.shape[1]

                for idx in range(len(tracked)):
                    c_id = int(tracked.class_id[idx])
                    class_name = id_to_name.get(c_id, str(c_id))
                    conf_val = (
                        float(confs[idx])
                        if confs is not None and idx < len(confs)
                        else 0.0
                    )

                    max_confidence = max(max_confidence, conf_val)

                    raw_tid = tracker_ids[idx] if tracker_ids is not None else None
                    tid = (
                        int(raw_tid)
                        if raw_tid is not None and int(raw_tid) >= 0
                        else -1
                    )

                    if tid >= 0:
                        tracks_out.append((tid, class_name))

                    should_fire = True
                    if stationary_enabled and tid >= 0:
                        should_fire = stationary_filter.should_trigger(
                            cam_name=name,
                            track_id=tid,
                            class_name=class_name,
                            xyxy=tracked.xyxy[idx],
                            frame_width=frame_w,
                            now_ts=now_ts,
                        )

                    if should_fire:
                        trigger_classes_set.add(class_name)
                        trigger_count += 1

                    box_list = [float(v) for v in tracked.xyxy[idx]]
                    track_details.append(
                        (tid, class_name, conf_val, box_list, should_fire)
                    )

            trigger_classes = sorted(trigger_classes_set)
            tracking_ms = (time.perf_counter() - stage_started) * 1000.0
            total_ms = (time.perf_counter() - frame_started) * 1000.0
            done_at = time.monotonic()
            last_heartbeat = done_at
            result = (
                name,
                generation,
                sequence,
                done_at,
                trigger_classes,
                trigger_count,
                tracks_out,
                max_confidence,
                track_details,
            )
            delivery_started = time.perf_counter()
            try:
                output_queue.put(result, timeout=5.0)
            except (queue.Full, ValueError, OSError):
                LOG.warning("Could not deliver inference result for %s seq=%s; dropping", name, sequence)
            delivery_ms = (time.perf_counter() - delivery_started) * 1000.0

            if perf_interval_sec > 0.0:
                now_perf = time.monotonic()
                stats = perf_stats.get(name)
                if stats is None:
                    stats = {
                        "window_start": now_perf,
                        "frames": 0.0,
                        "tiles": 0.0,
                        "detections": 0.0,
                        "tracks": 0.0,
                        "prepare_ms": 0.0,
                        "backend_ms": 0.0,
                        "merge_nms_ms": 0.0,
                        "policy_ms": 0.0,
                        "tracking_ms": 0.0,
                        "total_ms": 0.0,
                        "delivery_ms": 0.0,
                    }
                    perf_stats[name] = stats

                stats["frames"] += 1.0
                stats["tiles"] += float(len(batches))
                stats["detections"] += float(len(det))
                stats["tracks"] += float(len(tracked))
                stats["prepare_ms"] += prepare_ms
                stats["backend_ms"] += backend_ms
                stats["merge_nms_ms"] += merge_nms_ms
                stats["policy_ms"] += policy_ms
                stats["tracking_ms"] += tracking_ms
                stats["total_ms"] += total_ms
                stats["delivery_ms"] += delivery_ms

                elapsed = now_perf - stats["window_start"]
                if elapsed >= perf_interval_sec and stats["frames"] > 0:
                    count = stats["frames"]
                    avg = lambda key: stats[key] / count
                    LOG.info(
                        "Performance %s: %.1f fps | frames=%d tiles/frame=%.2f "
                        "detections/frame=%.2f tracks/frame=%.2f | avg ms/frame "
                        "prepare=%.1f backend=%.1f merge_nms=%.1f policy=%.1f "
                        "tracking=%.1f total=%.1f delivery=%.1f",
                        name,
                        count / max(elapsed, 0.001),
                        int(count),
                        stats["tiles"] / count,
                        stats["detections"] / count,
                        stats["tracks"] / count,
                        avg("prepare_ms"),
                        avg("backend_ms"),
                        avg("merge_nms_ms"),
                        avg("policy_ms"),
                        avg("tracking_ms"),
                        avg("total_ms"),
                        avg("delivery_ms"),
                    )
                    perf_stats[name] = {
                        "window_start": now_perf,
                        "frames": 0.0,
                        "tiles": 0.0,
                        "detections": 0.0,
                        "tracks": 0.0,
                        "prepare_ms": 0.0,
                        "backend_ms": 0.0,
                        "merge_nms_ms": 0.0,
                        "policy_ms": 0.0,
                        "tracking_ms": 0.0,
                        "total_ms": 0.0,
                        "delivery_ms": 0.0,
                    }
    except BaseException:
        LOG.exception("Inference process failed")
        raise
    finally:
        if detector is not None and hasattr(detector, "close"):
            try:
                detector.close()
            except Exception:
                LOG.debug("Error closing backend detector", exc_info=True)


@dataclass
class FramePacket:
    frame: np.ndarray
    timestamp: float
    sequence: int
    generation: int
    captured_at_wall: float | None = None


@dataclass
class TrackRecord:
    camera: str
    session: int
    track_id: int
    object_class: str
    first_seen_mono: float
    first_seen_iso: str
    last_seen_mono: float
    last_seen_iso: str
    detections: int = 1


class TrackCsvWriter:
    """Append-only CSV of completed tracks; one writer process only."""

    FIELDS = (
        "camera", "session", "track_id", "object_class",
        "first_seen", "last_seen", "duration_seconds", "detections",
    )

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._ensure_header()

    def _ensure_header(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists() or self.path.stat().st_size == 0:
                with self.path.open("w", newline="", encoding="utf-8") as fh:
                    csv.writer(fh).writerow(self.FIELDS)
        except OSError:
            LOG.exception("Could not initialize track CSV at %s", self.path)

    def append(self, rows: list[tuple]) -> None:
        if not rows:
            return
        with self._lock:
            try:
                with self.path.open("a", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    for row in rows:
                        writer.writerow(row)
            except OSError:
                LOG.exception("Failed to append %d track rows to %s", len(rows), self.path)


class MeshtasticNotifier:
    """Background Meshtastic alert sender with per-camera toggles, class filters, and per-cam+class cooldowns."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.root_cfg = cfg if isinstance(cfg, dict) else {}
        tcfg = self.root_cfg.get("meshtastic", {}) if isinstance(self.root_cfg.get("meshtastic"), dict) else {}
        self.tcfg = tcfg
        self.cams_cfg = self.root_cfg.get("cameras", {}) if isinstance(self.root_cfg.get("cameras"), dict) else {}
        self.enabled = bool(tcfg.get("enabled", False))
        self.port = str(tcfg.get("port") or "").strip() or None
        self.channel_index = int(tcfg.get("channel_index", 0))
        self.default_classes = [str(c).lower() for c in (tcfg.get("classes") or ["person"])]
        self.default_cooldown = max(1.0, float(tcfg.get("cooldown_seconds", 60.0)))
        self.prefix = str(tcfg.get("prefix", "Bipod")).strip() or "Bipod"
        self._last_sent: dict[tuple[str, str], float] = {}
        self._q: queue.Queue[str] = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _cam_cfg(self, camera: str) -> dict[str, Any]:
        c = self.cams_cfg.get(camera, {})
        return c if isinstance(c, dict) else {}

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._worker, name="meshtastic-tx", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def notify(self, camera: str, class_name: str, track_id: int) -> None:
        if not self.enabled:
            return
        cam_cfg = self._cam_cfg(camera)
        if not _mesh_allow_and_cooldown(
            notifier_cfg=self.tcfg,
            cam_cfg=cam_cfg,
            cam_toggle_key="meshtastic",
            cam_classes_key="meshtastic_classes",
            cam_blocked_key="meshtastic_blocked_classes",
            default_classes=self.default_classes,
            default_cooldown=self.default_cooldown,
            last_sent=self._last_sent,
            camera=camera,
            class_name=class_name,
            now=time.monotonic(),
        ):
            return
        msg = f"{self.prefix}: {class_name} on {camera} (#{track_id}) @ {time.strftime('%H:%M:%S')}"
        try:
            self._q.put_nowait(msg)
        except queue.Full:
            pass

    def _worker(self) -> None:
        try:
            import meshtastic
            import meshtastic.serial_interface
        except ImportError:
            LOG.warning("meshtastic.enabled is true, but meshtastic package is not installed")
            return

        iface = None
        while not self._stop.is_set():
            try:
                msg = self._q.get(timeout=0.2)
            except queue.Empty:
                continue

            for attempt in range(2):
                try:
                    if iface is None:
                        LOG.info("Connecting to Meshtastic node (port=%s)", self.port or "auto")
                        iface = (
                            meshtastic.serial_interface.SerialInterface(self.port)
                            if self.port
                            else meshtastic.serial_interface.SerialInterface()
                        )
                    iface.sendText(msg, channelIndex=self.channel_index)
                    LOG.info("Meshtastic alert sent: %s", msg)
                    break
                except Exception as exc:
                    LOG.warning("Meshtastic send failed (attempt %d): %s", attempt + 1, exc)
                    if iface is not None:
                        try:
                            iface.close()
                        except Exception:
                            pass
                        iface = None
                    time.sleep(2.0)

        if iface is not None:
            try:
                iface.close()
            except Exception:
                pass


class MeshCoreNotifier:
    """Asynchronous MeshCore alert sender running on a dedicated worker thread."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        mcfg = cfg.get("meshcore", {}) if isinstance(cfg, dict) else {}
        self.enabled = bool(mcfg.get("enabled", False))
        self.transport = str(mcfg.get("transport", "serial")).strip().lower() or "serial"
        self.port = str(mcfg.get("port") or "").strip() or None
        self.tcp_port = int(mcfg.get("tcp_port", 5000))
        self.channel_index = int(mcfg.get("channel_index", 0))
        self.recipient = str(mcfg.get("recipient") or "").strip() or None
        self.classes = {str(c).lower() for c in (mcfg.get("classes") or ["person"])}
        self.cooldown = max(5.0, float(mcfg.get("cooldown_seconds", 60.0)))
        self.prefix = str(mcfg.get("prefix", "Bipod")).strip() or "Bipod"
        self._last_sent: dict[str, float] = {}
        self._q: queue.Queue[str] = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run_loop, name="meshcore-tx", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def notify(self, camera: str, class_name: str, track_id: int) -> None:
        if not self.enabled:
            return
        if self.classes and class_name.lower() not in self.classes:
            return
        now = time.monotonic()
        if now - self._last_sent.get(camera, 0.0) < self.cooldown:
            return
        self._last_sent[camera] = now
        msg = f"{self.prefix}: {class_name} on {camera} (#{track_id}) @ {time.strftime('%H:%M:%S')}"
        try:
            self._q.put_nowait(msg)
        except queue.Full:
            pass

    def _run_loop(self) -> None:
        try:
            from meshcore import MeshCore
        except ImportError:
            LOG.warning("meshcore.enabled is true, but meshcore package is not installed")
            return

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._worker(MeshCore))
        finally:
            loop.close()

    async def _connect(self, mc_cls: Any) -> Any:
        if self.transport == "ble":
            if not self.port:
                raise ValueError("meshcore.port (BLE address) is required when transport='ble'")
            return await mc_cls.create_ble(self.port)
        if self.transport == "tcp":
            if not self.port:
                raise ValueError("meshcore.port (host) is required when transport='tcp'")
            return await mc_cls.create_tcp(self.port, self.tcp_port)
        return await mc_cls.create_serial(self.port)

    async def _send_one(self, mc: Any, msg: str) -> None:
        if self.recipient:
            contact = mc.get_contact_by_name(self.recipient)
            target = contact if contact is not None else self.recipient
            await mc.commands.send_msg(target, msg)
        else:
            await mc.commands.send_chan_msg(self.channel_index, msg)

    async def _worker(self, mc_cls: Any) -> None:
        mc = None
        while not self._stop.is_set():
            try:
                msg = self._q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.2)
                continue

            for attempt in range(2):
                try:
                    if mc is None:
                        LOG.info("Connecting to MeshCore node (transport=%s port=%s)", self.transport, self.port or "auto")
                        mc = await self._connect(mc_cls)
                    await self._send_one(mc, msg)
                    LOG.info("MeshCore alert sent: %s", msg)
                    break
                except Exception as exc:
                    LOG.warning("MeshCore send failed (attempt %d): %s", attempt + 1, exc)
                    if mc is not None:
                        try:
                            await mc.disconnect()
                        except Exception:
                            pass
                        mc = None
                    await asyncio.sleep(2.0)

        if mc is not None:
            try:
                await mc.disconnect()
            except Exception:
                pass


def _mesh_allow_and_cooldown(
    notifier_cfg: dict[str, Any],
    cam_cfg: dict[str, Any],
    cam_toggle_key: str,
    cam_classes_key: str,
    cam_blocked_key: str,
    default_classes: list[str],
    default_cooldown: float,
    last_sent: dict[tuple[str, str], float],
    camera: str,
    class_name: str,
    now: float,
) -> bool:
    """Return True if an alert for (camera, class_name) should be enqueued."""
    if not bool(notifier_cfg.get("enabled", False)):
        return False

    if cam_toggle_key in cam_cfg and cam_cfg.get(cam_toggle_key) is not None:
        if not bool(cam_cfg.get(cam_toggle_key)):
            return False

    cls_norm = str(class_name or "").strip().lower()
    if not cls_norm:
        return False

    raw_allowed = (
        cam_cfg.get(cam_classes_key)
        if cam_cfg.get(cam_classes_key) is not None
        else notifier_cfg.get("classes", default_classes)
    )
    allowed = {str(c).strip().lower() for c in (raw_allowed or []) if str(c).strip()}
    if allowed and cls_norm not in allowed:
        return False

    raw_blocked = (
        cam_cfg.get(cam_blocked_key)
        if cam_cfg.get(cam_blocked_key) is not None
        else notifier_cfg.get("blocked_classes", [])
    )
    blocked = {str(c).strip().lower() for c in (raw_blocked or []) if str(c).strip()}
    if cls_norm in blocked:
        return False

    cooldown = max(
        1.0,
        float(
            cam_cfg.get(
                f"{cam_toggle_key}_cooldown_seconds",
                notifier_cfg.get("cooldown_seconds", default_cooldown),
            )
        ),
    )
    key = (str(camera), cls_norm)
    if now - last_sent.get(key, 0.0) < cooldown:
        return False

    last_sent[key] = now
    return True


class TrackLedger:
    """Accumulates object tracks and per-recording trigger classes."""

    def __init__(
        self,
        writer: TrackCsvWriter | None,
        expiry_seconds: float = 15.0,
        min_duration_seconds: float = 0.0,
        notifier: MeshtasticNotifier | None = None,
    ) -> None:
        self.writer = writer
        self.notifier = notifier
        self.expiry_seconds = max(1.0, float(expiry_seconds))
        self.min_duration_seconds = max(0.0, float(min_duration_seconds))
        self.active: dict[tuple[int, str, int], TrackRecord] = {}
        self.recording_classes: dict[tuple[int, str], set[str]] = {}
        self._lock = threading.RLock()

    def update(
        self,
        camera: str,
        session: int,
        tracks: list[tuple[int, str]],
        now_mono: float,
        trigger_classes: list[str] | None = None,
    ) -> None:
        if not tracks and not trigger_classes:
            with self._lock:
                self._expire_locked(now_mono)
            return

        now_iso_local = now_iso()
        with self._lock:
            for track_id, class_name in tracks:
                key = (session, camera, int(track_id))
                rec = self.active.get(key)
                if rec is None:
                    self.active[key] = TrackRecord(
                        camera=camera,
                        session=session,
                        track_id=int(track_id),
                        object_class=class_name,
                        first_seen_mono=now_mono,
                        first_seen_iso=now_iso_local,
                        last_seen_mono=now_mono,
                        last_seen_iso=now_iso_local,
                        detections=1,
                    )
                    if self.notifier is not None:
                        self.notifier.notify(camera, class_name, int(track_id))
                else:
                    rec.object_class = class_name
                    rec.last_seen_mono = now_mono
                    rec.last_seen_iso = now_iso_local
                    rec.detections += 1

            if trigger_classes:
                self.recording_classes.setdefault((session, camera), set()).update(trigger_classes)

            self._expire_locked(now_mono)

    def get_recording_classes(self, camera: str, session: int) -> set[str]:
        with self._lock:
            return set(self.recording_classes.get((session, camera), set()))

    def clear_recording_classes(self, camera: str, session: int) -> None:
        with self._lock:
            self.recording_classes.pop((session, camera), None)

    def _row_for(self, rec: TrackRecord) -> tuple | None:
        duration = max(0.0, rec.last_seen_mono - rec.first_seen_mono)
        if duration < self.min_duration_seconds:
            return None
        return (
            rec.camera,
            rec.session,
            rec.track_id,
            rec.object_class,
            rec.first_seen_iso,
            rec.last_seen_iso,
            round(duration, 2),
            rec.detections,
        )

    def expire(self, now_mono: float | None = None) -> None:
        with self._lock:
            self._expire_locked(time.monotonic() if now_mono is None else now_mono)

    def _expire_locked(self, now_mono: float) -> None:
        rows: list[tuple] = []
        stale = [k for k, r in self.active.items() if now_mono - r.last_seen_mono > self.expiry_seconds]
        for key in stale:
            rec = self.active.pop(key, None)
            if rec is not None:
                row = self._row_for(rec)
                if row:
                    rows.append(row)
        if rows and self.writer is not None:
            self.writer.append(rows)

    def finalize_camera(self, camera: str, reason: str = "") -> None:
        with self._lock:
            rows: list[tuple] = []
            for key in [k for k in self.active if k[1] == camera]:
                rec = self.active.pop(key, None)
                if rec is not None:
                    row = self._row_for(rec)
                    if row:
                        rows.append(row)
            if rows and self.writer is not None:
                self.writer.append(rows)
                LOG.info("Wrote %d track rows for camera %s (%s)", len(rows), camera, reason or "closed")

    def flush(self, reason: str = "") -> None:
        with self._lock:
            rows: list[tuple] = []
            for key in list(self.active):
                rec = self.active.pop(key, None)
                if rec is not None:
                    row = self._row_for(rec)
                    if row:
                        rows.append(row)
            if rows and self.writer is not None:
                self.writer.append(rows)
                LOG.info("Wrote %d track rows (%s)", len(rows), reason or "flush")


class StorageManager:
    """SQLite event index and disk space manager across nested event trees."""

    def __init__(self, cfg: dict[str, Any], output: Path, folder_order: list[str] | None = None):
        self.cfg = cfg
        self.output = output
        self.folder_order = _resolve_folder_order(folder_order)
        self.enabled = bool(cfg.get("enabled", True))
        self.max_bytes = max(0, int(float(cfg.get("max_size_gb", 100)) * 1024**3))
        self.min_free = max(0, int(float(cfg.get("minimum_free_disk_gb", 10)) * 1024**3))
        self.trigger = float(cfg.get("cleanup_trigger_percent", 95)) / 100.0
        self.target = float(cfg.get("cleanup_target_percent", 85)) / 100.0
        self.retention_days = max(0, int(cfg.get("retention_days", 30)))
        self.interval = max(30, int(cfg.get("cleanup_interval_minutes", 10)) * 60)
        self.lock = threading.RLock()
        self._closed = False
        self._partial_cache_bytes: int = 0
        self._partial_cache_at: float = 0.0
        self._disk_free_cache_bytes: int = 0
        self._disk_free_cache_at: float = 0.0
        self.db = sqlite3.connect(output / "bipod-index.sqlite3", timeout=30, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                camera TEXT NOT NULL,
                path TEXT NOT NULL UNIQUE,
                started TEXT NOT NULL,
                ended TEXT NOT NULL,
                size INTEGER NOT NULL,
                duration REAL NOT NULL,
                objects TEXT DEFAULT '',
                label TEXT DEFAULT '',
                protected INTEGER DEFAULT 0,
                status TEXT DEFAULT 'complete'
            )"""
        )
        try:
            self.db.execute("ALTER TABLE events ADD COLUMN label TEXT DEFAULT ''")
        except sqlite3.OperationalError:
            pass
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_events_started ON events(started)")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_events_label ON events(label)")
        self.db.commit()
        self.reconcile()

    def get_free_disk_bytes(self, max_age_sec: float = 2.0) -> int:
        now = time.monotonic()
        if (now - self._disk_free_cache_at) < max_age_sec:
            return self._disk_free_cache_bytes
        free_bytes = shutil.disk_usage(self.output).free
        self._disk_free_cache_bytes = int(free_bytes)
        self._disk_free_cache_at = now
        return self._disk_free_cache_bytes

    def _validate_media(self, path: Path) -> tuple[bool, float]:
        if not path.is_file() or path.stat().st_size < 4096:
            return False, 0.0
        probe = cv2.VideoCapture(str(path))
        try:
            if not probe.isOpened():
                return False, 0.0
            ok, frame = probe.read()
            if not ok or frame is None or frame.size == 0:
                return False, 0.0
            fps = float(probe.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = float(probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            duration = round(frames / fps, 2) if fps > 0 and frames > 0 else 0.0
            return True, duration
        finally:
            probe.release()

    def reconcile(self) -> None:
        with self.lock:
            rows = self.db.execute("SELECT id, path FROM events").fetchall()
            known = {str(Path(raw).resolve()) for _, raw in rows}
            for event_id, raw in rows:
                if not Path(raw).is_file():
                    self.db.execute("DELETE FROM events WHERE id=?", (event_id,))

            for partial in sorted(self.output.glob("**/*.partial.mp4")):
                try:
                    ok, duration = self._validate_media(partial)
                    if ok:
                        recovered = partial.with_name("recovered_" + partial.name.replace(".partial", ""))
                        if recovered.exists():
                            recovered = partial.with_name(
                                f"recovered_{uuid.uuid4().hex[:6]}_{partial.name.replace('.partial', '')}"
                            )
                        os.replace(partial, recovered)
                        LOG.warning("Recovered readable partial recording: %s (duration=%.1fs)", recovered.name, duration)
                    else:
                        LOG.warning(
                            "Preserving unverified/small partial recording (%d bytes): %s",
                            partial.stat().st_size if partial.exists() else 0,
                            partial.name,
                        )
                except Exception:
                    LOG.exception("Could not inspect partial recording %s", partial)

            for path in sorted(self.output.glob("**/*.mp4")):
                if path.name.endswith(".partial.mp4"):
                    continue
                resolved = str(path.resolve())
                if resolved in known:
                    continue
                try:
                    st = path.stat()
                    is_recovered = path.name.startswith("recovered_")
                    protected = path.with_suffix(path.suffix + ".protect").exists() or is_recovered
                    _, duration = self._validate_media(path)
                    ts_utc = datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds")

                    label = ""
                    try:
                        rel = path.relative_to(self.output)
                        if "label" in self.folder_order:
                            lbl_idx = self.folder_order.index("label")
                            if len(rel.parts) > lbl_idx + 1:
                                label = rel.parts[lbl_idx]
                    except ValueError:
                        pass

                    self.db.execute(
                        "INSERT OR IGNORE INTO events "
                        "(id, camera, path, started, ended, size, duration, objects, label, protected, status) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            path.stem,
                            "recovered",
                            str(path),
                            ts_utc,
                            ts_utc,
                            st.st_size,
                            duration,
                            "",
                            label,
                            int(protected),
                            "recovered",
                        ),
                    )
                except OSError:
                    LOG.exception("Could not index %s", path)
            self.db.commit()

    def register(self, event: dict[str, Any]) -> None:
        path = Path(event["path"])
        try:
            size = path.stat().st_size
        except OSError:
            LOG.error("Finalized recording missing: %s", path)
            return

        def _to_utc(raw_ts: str) -> str:
            try:
                return datetime.fromisoformat(raw_ts).astimezone(timezone.utc).isoformat(timespec="seconds")
            except (ValueError, TypeError):
                return raw_ts

        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO events "
                "(id, camera, path, started, ended, size, duration, objects, label, protected, status) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    event["id"],
                    event["camera"],
                    str(path),
                    _to_utc(event["started"]),
                    _to_utc(event["ended"]),
                    size,
                    event["duration"],
                    event.get("objects", ""),
                    event.get("label", ""),
                    int(event.get("protected", False)),
                    "complete",
                ),
            )
            self.db.commit()

    def disk_accounting(self, force_refresh: bool = False) -> dict[str, int]:
        with self.lock:
            row = self.db.execute("SELECT COALESCE(SUM(size), 0) FROM events").fetchone()
            indexed_bytes = int(row[0] or 0)
        now = time.monotonic()
        if force_refresh or (now - self._partial_cache_at) >= 5.0:
            partial_bytes = 0
            try:
                for p in self.output.glob("**/*.partial.mp4"):
                    try:
                        partial_bytes += p.stat().st_size
                    except OSError:
                        pass
            except OSError:
                pass
            self._partial_cache_bytes = partial_bytes
            self._partial_cache_at = now
        else:
            partial_bytes = self._partial_cache_bytes

        try:
            free_bytes = self.get_free_disk_bytes(max_age_sec=0.0 if force_refresh else 2.0)
        except OSError:
            free_bytes = 0
        return {
            "indexed_bytes": indexed_bytes,
            "partial_bytes": partial_bytes,
            "total_archive_bytes": indexed_bytes + partial_bytes,
            "disk_free_bytes": free_bytes,
        }

    def cleanup_once(self) -> None:
        if not self.enabled:
            return
        try:
            with self.lock:
                if self._closed:
                    return
                rows = self.db.execute(
                    "SELECT id, path, size, started, protected FROM events "
                    "WHERE status IN ('complete', 'recovered') ORDER BY started ASC"
                ).fetchall()
                acct = self.disk_accounting(force_refresh=True)
                indexed_usage = acct["indexed_bytes"]
                total_usage = acct["total_archive_bytes"]
                free = acct["disk_free_bytes"]
                quota_hot = self.max_bytes > 0 and total_usage >= self.max_bytes * self.trigger
                disk_hot = free < self.min_free
                cutoff = time.time() - self.retention_days * 86400 if self.retention_days else None
                if not (quota_hot or disk_hot or cutoff is not None):
                    return
                target = int(self.max_bytes * self.target) if self.max_bytes else 0
                for event_id, raw, size, started, protected in rows:
                    marker = Path(raw + ".protect")
                    if protected or marker.exists():
                        if not protected:
                            self.db.execute("UPDATE events SET protected=1 WHERE id=?", (event_id,))
                        continue
                    expired = False
                    if cutoff is not None:
                        try:
                            expired = datetime.fromisoformat(started).timestamp() < cutoff
                        except (ValueError, TypeError):
                            pass
                    must_free = (disk_hot and free < self.min_free) or (
                        quota_hot and total_usage > target and indexed_usage > 0
                    )
                    if not expired and not must_free:
                        continue
                    try:
                        ev_path = Path(raw)
                        ev_path.unlink(missing_ok=True)
                        tracks_dir = ev_path.parent / f"{ev_path.stem}_tracks"
                        if tracks_dir.is_dir():
                            shutil.rmtree(tracks_dir, ignore_errors=True)
                        self.db.execute("DELETE FROM events WHERE id=?", (event_id,))
                        indexed_usage = max(0, indexed_usage - int(size))
                        total_usage = max(0, total_usage - int(size))
                        free += int(size)
                        LOG.info("Removed oldest archive event %s (%d bytes)", event_id, size)
                    except OSError:
                        LOG.exception("Could not remove archive item %s", raw)
                self.db.commit()
                if shutil.disk_usage(self.output).free < self.min_free:
                    LOG.critical("Disk reserve remains below configured minimum (%d bytes)", self.min_free)
        except Exception:
            LOG.exception("Storage cleanup failed")

    def run(self, stop: threading.Event) -> None:
        while not stop.wait(self.interval):
            self.cleanup_once()

    def close(self) -> None:
        with self.lock:
            if self._closed:
                return
            self._closed = True
            self.db.commit()
            self.db.close()


def _build_event_paths(
    output_dir: Path,
    cam_name: str,
    event_id: str,
    label: str,
    stamp_str: str,
    day_str: str,
    folder_order: list[str] | None = None,
) -> tuple[Path, Path]:
    """Build event path using configurable folder order (default: label/date/camera) + anti-collision."""
    safe_label = _sanitise_label(label or "unclassified")
    order = _resolve_folder_order(folder_order)
    token_map = {
        "label": safe_label,
        "date": day_str,
        "camera": safe_name(cam_name),
    }
    target_dir = output_dir
    for tok in order:
        part = token_map.get(tok)
        if part:
            target_dir = target_dir / part
    target_dir.mkdir(parents=True, exist_ok=True)

    base_stem = f"{safe_name(cam_name)}_{stamp_str}_{safe_label}_{event_id}"
    final_path = target_dir / f"{base_stem}.mp4"
    suffix_idx = 1
    while final_path.exists():
        final_path = target_dir / f"{base_stem}_{suffix_idx:03d}.mp4"
        suffix_idx += 1

    tmp_path = target_dir / f"{final_path.stem}.partial.mp4"
    return tmp_path, final_path


class CameraRecorder:
    """Per-camera ring buffer, event video writer, and peak-track JPEG exporter."""

    def __init__(
        self,
        name: str,
        cfg: dict[str, Any],
        output: Path,
        storage: StorageManager,
        ledger: TrackLedger,
        session_provider: Callable[[], int],
    ):
        self.name = name
        self.cfg = cfg
        self.output = output
        self.storage = storage
        self.ledger = ledger
        self.session_provider = session_provider
        self.rec = cfg.get("recording", {})
        self.folder_order = _resolve_folder_order(self.rec.get("folder_order"))
        self.pre_seconds = max(0.0, float(self.rec.get("prebuffer_seconds", 8.0)))
        self.prebuffer_max_bytes = max(0, int(float(self.rec.get("prebuffer_max_mb", 128)) * 1024**2))
        self.buffer_bytes = 0
        self.grace = max(0.0, float(self.rec.get("post_event_seconds", 15.0)))
        self.max_event = max(0.0, float(self.rec.get("max_event_seconds", 3600.0)))
        self.buffer: deque[FramePacket] = deque()
        self.last_activity = 0.0
        self.active_classes: set[str] = set()
        self.peak_confidence: float = 0.0
        self.primary_track_id: int = 0
        self._best_track_candidates: dict[int, dict[str, Any]] = {}
        self.writer: cv2.VideoWriter | None = None
        self.writer_size: tuple[int, int] | None = None
        self.tmp: Path | None = None
        self.final: Path | None = None
        self.event_id: str | None = None
        self.event_stamp = ""
        self.event_day = ""
        self.event_start = 0.0
        self.event_start_iso = ""
        self.last_written = -1.0
        self.last_frame_at = 0.0
        self.last_disk_check = 0.0
        self.last_disk_refusal_log = 0.0
        self.suppressed_disk_refusals = 0
        self.disk_reserve_log_interval = 60.0
        self.inference_at = 0.0
        self.inference_count = 0
        self.error_count = 0
        self.last_error = ""

    def note_inference(self, generation: int, current_generation: int, result: tuple) -> None:
        if generation != current_generation:
            return
        track_details = result[8] if len(result) >= 9 else []
        _name, _gen, _seq, _result_time, trigger_classes, trigger_count, tracks, max_conf = result[:8]
        now = time.monotonic()
        self.inference_at = now
        self.inference_count += 1
        if trigger_count:
            self.last_activity = now
            self.active_classes.update(trigger_classes)
            try:
                conf_val = float(max_conf or 0.0)
            except (TypeError, ValueError):
                conf_val = 0.0
            if conf_val >= self.peak_confidence:
                self.peak_confidence = conf_val
                if tracks and isinstance(tracks, list) and isinstance(tracks[0], (tuple, list)):
                    try:
                        self.primary_track_id = int(tracks[0][0])
                    except (TypeError, ValueError):
                        pass
        if self.writer is not None and track_details:
            self._update_best_track_candidates(_gen, _seq, _result_time, track_details)

    def _start(self, packet: FramePacket) -> None:
        try:
            free_bytes = self.storage.get_free_disk_bytes(max_age_sec=2.0)
            if free_bytes < self.storage.min_free:
                now_mono = time.monotonic()
                self.suppressed_disk_refusals += 1
                if (now_mono - self.last_disk_refusal_log) >= self.disk_reserve_log_interval:
                    free_gib = free_bytes / (1024**3)
                    min_gib = self.storage.min_free / (1024**3)
                    shortfall_mib = max(0.0, (self.storage.min_free - free_bytes) / (1024**2))
                    extra = (
                        f" ({self.suppressed_disk_refusals - 1} more suppressed in last "
                        f"{int(now_mono - self.last_disk_refusal_log)}s)"
                        if self.last_disk_refusal_log > 0 and self.suppressed_disk_refusals > 1
                        else ""
                    )
                    LOG.error(
                        "Refusing event for %s: free space %.2f GiB (%d B) is below minimum reserve %.2f GiB "
                        "(%d B; shortfall %.1f MiB)%s",
                        self.name,
                        free_gib,
                        free_bytes,
                        min_gib,
                        self.storage.min_free,
                        shortfall_mib,
                        extra,
                    )
                    self.last_disk_refusal_log = now_mono
                    self.suppressed_disk_refusals = 0
                return
            if self.suppressed_disk_refusals > 0:
                LOG.info(
                    "Disk reserve recovered for %s (free %.2f GiB >= %.2f GiB reserve; "
                    "%d earlier refusal(s) had occurred)",
                    self.name,
                    free_bytes / (1024**3),
                    self.storage.min_free / (1024**3),
                    self.suppressed_disk_refusals,
                )
                self.suppressed_disk_refusals = 0
        except OSError as exc:
            self.error_count += 1
            self.last_error = str(exc)
            LOG.exception("Disk check failed before starting event for %s", self.name)
            return

        self.event_id = uuid.uuid4().hex[:12]
        now_local = datetime.now()
        self.event_stamp = now_local.strftime("%Y%m%d_%H%M%S")
        self.event_day = now_local.strftime("%Y-%m-%d")

        session = self.session_provider()
        initial_classes = set(self.active_classes) | self.ledger.get_recording_classes(self.name, session)
        initial_label = build_event_label(initial_classes)

        try:
            self.tmp, self.final = _build_event_paths(
                self.output,
                self.name,
                self.event_id,
                initial_label,
                self.event_stamp,
                self.event_day,
                folder_order=self.folder_order,
            )
        except OSError as exc:
            self.error_count += 1
            self.last_error = str(exc)
            self.tmp = self.final = self.event_id = None
            LOG.exception("Could not create event directory for %s", self.name)
            return

        h, w = packet.frame.shape[:2]
        # Warn once per event if the byte cap truncates the configured pre-roll.
        if self.prebuffer_max_bytes > 0 and self.pre_seconds > 0:
            fps_est = float(self.rec.get("fps", 15))
            est_frame_bytes = int(w) * int(h) * 3
            needed_bytes = int(est_frame_bytes * fps_est * self.pre_seconds)
            if needed_bytes > self.prebuffer_max_bytes:
                effective_s = self.prebuffer_max_bytes / max(1.0, est_frame_bytes * fps_est)
                LOG.warning(
                    "Camera %s prebuffer capped: prebuffer_seconds=%.1f but "
                    "prebuffer_max_mb=%.0f only allows ~%.1fs at %dx%d@%.0ffps; "
                    "raise recording.prebuffer_max_mb to >=%.0f MB for full pre-roll",
                    self.name,
                    self.pre_seconds,
                    self.prebuffer_max_bytes / (1024 ** 2),
                    effective_s,
                    w, h, fps_est,
                    (needed_bytes / (1024 ** 2)) * 1.2,
                )
        try:
            fps = float(self.rec.get("fps", 15))
            writer = _make_video_writer(self.tmp, fps, w, h, self.rec)
        except Exception as exc:
            self.error_count += 1
            self.last_error = str(exc)
            self.tmp = self.final = self.event_id = None
            LOG.exception("Could not initialize video writer for %s", self.name)
            return

        if writer is None or not writer.isOpened():
            self.error_count += 1
            self.last_error = "VideoWriter did not open"
            try:
                if writer is not None:
                    writer.release()
            except Exception:
                pass
            if self.tmp is not None:
                self.tmp.unlink(missing_ok=True)
            self.tmp = self.final = self.event_id = None
            LOG.error("Video writer did not open for %s", self.name)
            return

        self.writer = writer
        self.writer_size = (w, h)
        self.event_start = packet.timestamp
        self.event_start_iso = now_iso()
        self.last_written = -1.0
        self.last_disk_check = packet.timestamp
        self._best_track_candidates.clear()

        cutoff = packet.timestamp - self.pre_seconds
        pre_packets = [
            item for item in self.buffer
            if item.timestamp >= cutoff and item.frame.shape[:2] == (h, w)
        ]
        if not pre_packets and self.buffer and self.buffer[-1].frame.shape[:2] == (h, w):
            pre_packets = [self.buffer[-1]]
        for item in pre_packets:
            self._write_frame(item)

        LOG.info("Recording event %s (%dx%d) on %s -> %s", self.event_id, w, h, self.name, self.final)

    def _write_frame(self, item: FramePacket) -> None:
        if self.writer is None:
            return
        if item.timestamp <= self.last_written:
            return
        if self.writer_size is not None and item.frame.shape[:2] != (self.writer_size[1], self.writer_size[0]):
            return
        try:
            self.writer.write(item.frame)
            self.last_written = item.timestamp
        except Exception as exc:
            self.error_count += 1
            self.last_error = str(exc)
            LOG.exception("Frame write failed for %s event %s", self.name, self.event_id)

    def _update_best_track_candidates(
        self,
        generation: int,
        sequence: int,
        result_time: float,
        track_details: list[tuple[int, str, float, list[float], bool]],
    ) -> None:
        """Record highest-confidence frame per track_id for the current event."""
        matched_pkt: FramePacket | None = None
        for pkt in reversed(self.buffer):
            if pkt.generation == generation and pkt.sequence == sequence:
                matched_pkt = pkt
                break
        if matched_pkt is None and self.buffer:
            matched_pkt = self.buffer[-1]
        if matched_pkt is None or matched_pkt.frame is None or matched_pkt.frame.size == 0:
            return

        copied_frame: np.ndarray | None = None
        for tid, cls_name, conf_val, box_xyxy, _should_fire in track_details:
            if int(tid) < 0:
                continue
            try:
                conf_f = float(conf_val)
            except (TypeError, ValueError):
                conf_f = 0.0
            prev = self._best_track_candidates.get(int(tid))
            if prev is None or conf_f > float(prev.get("confidence", -1.0)):
                if copied_frame is None:
                    copied_frame = matched_pkt.frame.copy()
                self._best_track_candidates[int(tid)] = {
                    "track_id": int(tid),
                    "class_name": str(cls_name or "unknown"),
                    "confidence": conf_f,
                    "xyxy": list(box_xyxy) if box_xyxy else [],
                    "frame": copied_frame,
                    "frame_ts": float(matched_pkt.timestamp),
                    "frame_wall_ts": (
                        float(matched_pkt.captured_at_wall)
                        if matched_pkt.captured_at_wall is not None
                        else None
                    ),
                }

    def _export_best_track_snapshots(self, final_path: Path) -> None:
        """Export highest-probability per-track plain JPEG snapshots next to the event video."""
        if not self._best_track_candidates:
            return
        snap_cfg = _get_snapshot_cfg(self.cfg)
        cam_cfg = self.cfg.get("cameras", {}).get(self.name)
        cam_cfg = cam_cfg if isinstance(cam_cfg, dict) else {}

        cam_snap = cam_cfg.get("snapshots")
        cam_snap = cam_snap if isinstance(cam_snap, dict) else {}

        enabled = bool(cam_snap.get("enabled", snap_cfg.get("enabled", True)))
        if not enabled:
            return

        raw_mode = cam_snap.get("mode", snap_cfg.get("mode", "crop"))
        mode = str(raw_mode or "crop").strip().lower()
        if mode in {"full_frame", "full"}:
            mode = "full"

        padding = float(cam_snap.get("crop_padding", snap_cfg.get("crop_padding", 0.15)))
        min_conf = float(cam_snap.get("min_confidence", snap_cfg.get("min_confidence", 0.0)))
        quality = int(cam_snap.get("jpeg_quality", snap_cfg.get("jpeg_quality", 85)))

        snap_dir = final_path.parent
        exported_count = 0

        for tid, cand in sorted(self._best_track_candidates.items()):
            conf_f = float(cand.get("confidence", 0.0) or 0.0)
            if conf_f < min_conf:
                continue
            full_frame = cand.get("frame")
            if full_frame is None or not isinstance(full_frame, np.ndarray) or full_frame.size == 0:
                continue

            cls_name = str(cand.get("class_name") or "unknown")
            xyxy = cand.get("xyxy") or []

            if mode == "crop":
                out_img = _crop_frame_with_padding(
                    full_frame, xyxy, padding=padding, fallback_full_frame=True
                )
            else:
                out_img = full_frame

            snap_name = f"{final_path.stem}_track_{tid:04d}_{_sanitise_label(cls_name)}_{conf_f:.2f}.jpg"
            if _write_plain_jpeg_atomic(out_img, snap_dir / snap_name, quality=quality):
                exported_count += 1

        if exported_count > 0:
            LOG.info("Exported %d track JPEG snapshot(s) to %s", exported_count, snap_dir)

    def _finish(self, end_mono: float) -> None:
        if self.writer is None:
            return
        writer = self.writer
        tmp = self.tmp
        final = self.final
        event_id = self.event_id
        event_stamp = self.event_stamp
        event_day = self.event_day
        start_mono = self.event_start
        start_iso = self.event_start_iso

        self.writer = None
        self.writer_size = None
        self.tmp = None
        self.final = None
        self.event_id = None
        self.event_stamp = ""
        self.event_day = ""
        self.event_start = 0.0
        self.event_start_iso = ""
        self.last_written = -1.0

        try:
            writer.release()
        except Exception as exc:
            self.error_count += 1
            self.last_error = str(exc)
            LOG.exception("Video writer release failed for %s", self.name)

        session = self.session_provider()
        recorded_classes = set(self.active_classes) | self.ledger.get_recording_classes(self.name, session)
        self.ledger.clear_recording_classes(self.name, session)

        if tmp is not None and final is not None and tmp.exists():
            try:
                final_label = build_event_label(recorded_classes)
                _, relabeled_final = _build_event_paths(
                    self.output,
                    self.name,
                    event_id or uuid.uuid4().hex[:12],
                    final_label,
                    event_stamp or datetime.now().strftime("%Y%m%d_%H%M%S"),
                    event_day or datetime.now().strftime("%Y-%m-%d"),
                    folder_order=self.folder_order,
                )
                if relabeled_final != final:
                    if final.exists():
                        relabeled_final = final
                    else:
                        final = relabeled_final

                os.replace(tmp, final)
                duration = round(max(0.0, end_mono - start_mono), 2)
                ended_iso = now_iso()
                objects_str = ",".join(sorted(recorded_classes))

                self.storage.register(
                    {
                        "id": event_id,
                        "camera": self.name,
                        "path": str(final),
                        "started": start_iso,
                        "ended": ended_iso,
                        "duration": duration,
                        "objects": objects_str,
                        "label": final_label,
                        "protected": False,
                    }
                )
                self._export_best_track_snapshots(final_path=final)
                LOG.info(
                    "Finished event %s on %s (%.1fs, label=%s, objects=%s)",
                    event_id,
                    self.name,
                    duration,
                    final_label,
                    objects_str or "none",
                )
            except Exception as exc:
                self.error_count += 1
                self.last_error = str(exc)
                LOG.exception("Could not finalize recording %s -> %s", tmp, final)
                tmp.unlink(missing_ok=True)
        elif tmp is not None:
            tmp.unlink(missing_ok=True)

        self.active_classes.clear()
        self.peak_confidence = 0.0
        self.primary_track_id = 0
        self._best_track_candidates.clear()

    def _trim_buffer(self, cutoff: float) -> None:
        while self.buffer and self.buffer[0].timestamp < cutoff:
            dropped = self.buffer.popleft()
            self.buffer_bytes = max(0, self.buffer_bytes - int(dropped.frame.nbytes))

        if self.prebuffer_max_bytes > 0:
            while len(self.buffer) > 1 and self.buffer_bytes > self.prebuffer_max_bytes:
                dropped = self.buffer.popleft()
                self.buffer_bytes = max(0, self.buffer_bytes - int(dropped.frame.nbytes))

    def step(self, packet: FramePacket) -> None:
        self.last_frame_at = packet.timestamp
        pkt_bytes = int(packet.frame.nbytes)
        self.buffer.append(packet)
        self.buffer_bytes += pkt_bytes
        self._trim_buffer(packet.timestamp - self.pre_seconds)

        active = (packet.timestamp - self.last_activity) <= self.grace
        if self.writer is not None and self.writer_size is not None:
            w, h = packet.frame.shape[1], packet.frame.shape[0]
            if (w, h) != self.writer_size:
                LOG.info(
                    "Resolution changed on %s (%dx%d -> %dx%d); rotating event recording",
                    self.name,
                    self.writer_size[0],
                    self.writer_size[1],
                    w,
                    h,
                )
                self._finish(packet.timestamp)

        if self.writer is None and active:
            self._start(packet)

        if self.writer is not None:
            self._write_frame(packet)
            reached_grace = not active
            reached_max = self.max_event > 0 and (packet.timestamp - self.event_start) >= self.max_event
            if reached_grace or reached_max:
                self._finish(packet.timestamp)
            elif packet.timestamp - self.last_disk_check >= 5.0:
                self.last_disk_check = packet.timestamp
                try:
                    if self.storage.get_free_disk_bytes(max_age_sec=2.0) < self.storage.min_free:
                        LOG.critical("Stopping event %s on %s: disk below reserve", self.event_id, self.name)
                        self._finish(packet.timestamp)
                except OSError:
                    pass

    def close(self, reason: str = "") -> None:
        if self.writer is not None:
            end_ts = self.last_written if self.last_written >= 0 else time.monotonic()
            self._finish(end_ts)
        self.buffer.clear()
        self.buffer_bytes = 0
        self.ledger.finalize_camera(self.name, reason=reason)


class TimelapseScheduler:
    """Periodic plain-JPEG snapshot saver per camera with disk safety checks."""

    def __init__(
        self,
        cfg: dict[str, Any],
        output_root: Path,
        cam_timelapse_overrides: dict[str, dict[str, Any] | None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.output_root = output_root
        self.tl_cfg = cfg.get("timelapse", {}) if isinstance(cfg.get("timelapse"), dict) else {}
        self.cam_overrides = cam_timelapse_overrides or {}
        self.global_enabled = bool(self.tl_cfg.get("enabled", False))
        self.default_interval = max(2.0, float(self.tl_cfg.get("interval_seconds", 300.0)))
        self.default_quality = max(1, min(100, int(self.tl_cfg.get("jpeg_quality", 85))))
        self.min_free_gb = max(0.0, float(self.tl_cfg.get("min_free_disk_gb", 5.0)))
        self._last_saved_mono: dict[str, float] = {}
        self._last_disk_warn_mono: float = 0.0
        self._last_err_log_mono: dict[str, float] = {}
        self._logged_disabled: bool = False
        self._logged_first_save: set[str] = set()

    def _effective_settings(self, cam_name: str) -> tuple[bool, float, int]:
        override = self.cam_overrides.get(cam_name)
        if not isinstance(override, dict):
            return self.global_enabled, self.default_interval, self.default_quality
        enabled = bool(override.get("enabled", self.global_enabled))
        interval = max(2.0, float(override.get("interval_seconds", self.default_interval)))
        quality = max(1, min(100, int(override.get("jpeg_quality", self.default_quality))))
        return enabled, interval, quality

    def _disk_ok(self) -> bool:
        if self.min_free_gb <= 0.0:
            return True
        try:
            free_gb = shutil.disk_usage(self.output_root).free / (1024**3)
        except OSError:
            return False
        if free_gb < self.min_free_gb:
            now = time.monotonic()
            if now - self._last_disk_warn_mono >= 60.0:
                LOG.warning(
                    "Timelapse skipped: free disk %.2f GiB below min_free_disk_gb %.2f GiB",
                    free_gb,
                    self.min_free_gb,
                )
                self._last_disk_warn_mono = now
            return False
        return True

    def maybe_capture(self, cam_name: str, packet: FramePacket) -> None:
        enabled, interval, quality = self._effective_settings(cam_name)
        if not enabled:
            if not self._logged_disabled:
                LOG.info("Timelapse disabled for camera %s (global_enabled=%s)", cam_name, self.global_enabled)
                self._logged_disabled = True
            return
        last = self._last_saved_mono.get(cam_name)
        if last is not None and (packet.timestamp - last) < interval:
            return
        if not self._disk_ok():
            return
        if self._save_frame(cam_name, packet, quality):
            self._last_saved_mono[cam_name] = packet.timestamp
            if cam_name not in self._logged_first_save:
                self._logged_first_save.add(cam_name)
                LOG.info("Timelapse capture active on %s (interval=%.1fs, quality=%d)", cam_name, interval, quality)

    def _save_frame(self, cam_name: str, packet: FramePacket, quality: int) -> bool:
        if packet.frame is None or packet.frame.size == 0:
            self._log_throttled_error(cam_name, "empty packet frame")
            return False
        now_local = (
            datetime.fromtimestamp(float(packet.captured_at_wall)).astimezone()
            if packet.captured_at_wall is not None
            else datetime.now().astimezone()
        )
        day_folder = now_local.strftime("%Y-%m-%d")
        stamp = now_local.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        safe_cam = safe_name(cam_name)
        target_dir = self.output_root / TIMELAPSE_ROOT_NAME / safe_cam / day_folder
        filename = f"{safe_cam}_{stamp}.jpg"
        final_path = target_dir / filename
        if _write_plain_jpeg_atomic(packet.frame, final_path, quality=quality):
            return True
        self._log_throttled_error(cam_name, f"failed writing JPEG {final_path}")
        return False

    def _log_throttled_error(self, cam_name: str, msg: str) -> None:
        now = time.monotonic()
        if now - self._last_err_log_mono.get(cam_name, 0.0) >= 60.0:
            LOG.warning("Timelapse error on %s: %s", cam_name, msg)
            self._last_err_log_mono[cam_name] = now


class Supervisor:
    """Owns camera capture processes, shared inference process, and recording state."""

    def __init__(self, cfg: dict[str, Any], ctx: Any):
        self.cfg = cfg
        self.ctx = ctx
        self.stop_event = threading.Event()
        self.shutdown_started_at: float | None = None
        self.session_no = 1
        self._session_lock = threading.Lock()
        self.output = resolve_path(cfg.get("recording", {}).get("output_dir", "Bipod_Events"))
        self.output.mkdir(parents=True, exist_ok=True)
        folder_order = _resolve_folder_order(cfg.get("recording", {}).get("folder_order"))
        self.storage = StorageManager(cfg.get("storage", {}), self.output, folder_order=folder_order)

        tracks_cfg = cfg.get("tracks", {}) if isinstance(cfg.get("tracks"), dict) else {}
        tracks_enabled = bool(tracks_cfg.get("enabled", True))
        tracks_csv_raw = tracks_cfg.get("csv", "tracks.csv")
        tracks_csv_path = resolve_path(tracks_csv_raw) if tracks_enabled else None
        self.track_writer = TrackCsvWriter(tracks_csv_path) if tracks_csv_path is not None else None
        self.notifier = MeshtasticNotifier(cfg)
        self.meshcore_notifier = MeshCoreNotifier(cfg)
        self.ledger = TrackLedger(
            writer=self.track_writer,
            expiry_seconds=float(tracks_cfg.get("expiry_seconds", 15.0)),
            min_duration_seconds=float(tracks_cfg.get("min_duration_seconds", 0.0)),
            notifier=self.notifier,
        )

        self.frame_queues: dict[str, mp.Queue] = {}
        self.infer_input_queues: dict[str, mp.Queue] = {}
        self.status_queue: mp.Queue = ctx.Queue(maxsize=64)
        self.result_queue: mp.Queue = ctx.Queue(maxsize=256)
        self.cam_procs: dict[str, mp.Process] = {}
        self.cam_stops: dict[str, Any] = {}
        self.cam_generations: dict[str, int] = {}
        self.cam_restarts: dict[str, int] = {}
        self.cam_next_start: dict[str, float] = {}
        self.cam_state: dict[str, str] = {}
        self.cam_detail: dict[str, str] = {}
        self.cam_last_packet_at: dict[str, float] = {}
        self.cam_last_infer_sent: dict[str, float] = {}
        self.recorders: dict[str, CameraRecorder] = {}

        self.cam_overrides: dict[str, dict[str, Any]] = {}
        self.cam_timelapse_overrides: dict[str, dict[str, Any] | None] = {}
        for name, item in cfg["cameras"].items():
            ov: dict[str, Any] = {}
            for k in (
                "confidence",
                "interval",
                "classes",
                "exclude",
                "frame_mode",
                "auto_max",
                "imgsz",
                "tile_size",
                "tile_overlap",
                "meshtastic",
                "meshtastic_classes",
                "meshtastic_blocked_classes",
                "meshtastic_cooldown_seconds",
            ):
                if k in item:
                    ov[k] = item[k]
            self.cam_overrides[name] = ov
            tl_ov = item.get("timelapse")
            self.cam_timelapse_overrides[name] = tl_ov if isinstance(tl_ov, dict) else None

        self.timelapse = TimelapseScheduler(
            cfg=cfg,
            output_root=self.output,
            cam_timelapse_overrides=self.cam_timelapse_overrides,
        )

        self.infer_proc: mp.Process | None = None
        self.infer_stop: Any = None
        self.infer_ready = False
        self.infer_last_activity = 0.0
        self.infer_restarts = 0
        self.infer_next_start = 0.0
        self.infer_instance_id = 0
        self.infer_pending_since: dict[tuple[str, int], float] = {}

        for name in cfg["cameras"]:
            self.frame_queues[name] = ctx.Queue(maxsize=4)
            self.infer_input_queues[name] = ctx.Queue(maxsize=2)
            self.cam_generations[name] = 0
            self.cam_restarts[name] = 0
            self.cam_next_start[name] = 0.0
            self.cam_state[name] = "init"
            self.cam_detail[name] = ""
            self.recorders[name] = CameraRecorder(
                name, cfg, self.output, self.storage, self.ledger, self.current_session
            )

    def current_session(self) -> int:
        with self._session_lock:
            return self.session_no

    def bump_session(self) -> int:
        with self._session_lock:
            self.session_no += 1
            return self.session_no

    def _start_camera(self, name: str) -> None:
        source = self.cfg["cameras"][name]["source"]
        stop_ev = self.ctx.Event()
        proc = self.ctx.Process(
            target=camera_process,
            args=(name, source, self.cfg, self.cam_generations[name], stop_ev, self.frame_queues[name], self.status_queue),
            name=f"cam-{safe_name(name)}",
        )
        proc.start()
        self.cam_procs[name] = proc
        self.cam_stops[name] = stop_ev
        self.cam_state[name] = "starting"
        self.cam_last_packet_at[name] = time.monotonic()
        LOG.info("Started camera worker %s (pid=%s)", name, proc.pid)

    def _stop_camera(self, name: str, reason: str, force: bool = False) -> None:
        proc = self.cam_procs.pop(name, None)
        stop_ev = self.cam_stops.pop(name, None)
        if proc is not None:
            terminate_process(proc, stop_ev, grace_sec=2.0, force_immediately=force)
        self.recorders[name].close(reason=reason)
        self.cam_state[name] = "stopped"
        self.cam_last_packet_at.pop(name, None)

    def _start_inference(self) -> None:
        det = self.cfg.get("detection", {})
        track = self.cfg.get("tracking", {})
        model_path = str(resolve_path(det["model"]))
        device = det.get("device")
        stop_ev = self.ctx.Event()
        self.infer_instance_id += 1
        while True:
            try:
                self.result_queue.get_nowait()
            except (queue.Empty, ValueError, OSError):
                break
        for q_in in self.infer_input_queues.values():
            while True:
                try:
                    q_in.get_nowait()
                except (queue.Empty, ValueError, OSError):
                    break
        proc = self.ctx.Process(
            target=inference_process,
            args=(
                model_path,
                device,
                det,
                track,
                self.cam_overrides,
                self.infer_input_queues,
                self.result_queue,
                stop_ev,
            ),
            name="inference",
        )
        proc.start()
        self.infer_proc = proc
        self.infer_stop = stop_ev
        self.infer_ready = False
        self.infer_last_activity = time.monotonic()
        self.infer_pending_since.clear()
        LOG.info("Started inference process (pid=%s, model=%s)", proc.pid, model_path)

    def _restart_inference(self, reason: str) -> None:
        health = self.cfg.get("health", {})
        max_restarts = int(health.get("max_inference_restarts", 0))
        if max_restarts and self.infer_restarts >= max_restarts:
            LOG.critical("Inference restart limit (%d) reached (%s); shutting down", max_restarts, reason)
            self.stop_event.set()
            return
        self.infer_restarts += 1
        backoff = min(30.0, float(self.infer_restarts))
        self.infer_next_start = time.monotonic() + backoff
        LOG.warning("Restarting inference process (%s); attempt #%d in %.1fs", reason, self.infer_restarts, backoff)
        old_proc = self.infer_proc
        old_stop = self.infer_stop
        self.infer_proc = None
        self.infer_stop = None
        self.infer_ready = False
        self.infer_pending_since.clear()
        terminate_process(old_proc, old_stop, grace_sec=1.0, force_immediately=True)

    def _drain_queues(self) -> None:
        while True:
            try:
                name, gen, state, detail = self.status_queue.get_nowait()
            except (queue.Empty, ValueError, OSError):
                break
            prev_gen = self.cam_generations.get(name, 0)
            if gen > prev_gen:
                self.cam_generations[name] = gen
                self.recorders[name].close(reason=f"stream generation {gen}")
                self.infer_pending_since = {k: v for k, v in self.infer_pending_since.items() if k[0] != name}
                q_in = self.infer_input_queues.get(name)
                if q_in is not None:
                    while True:
                        try:
                            q_in.get_nowait()
                        except (queue.Empty, ValueError, OSError):
                            break
            self.cam_state[name] = state
            self.cam_detail[name] = detail
            if state == "connected":
                self.cam_restarts[name] = 0
                self.cam_last_packet_at[name] = time.monotonic()
            LOG.info("Camera %s -> %s %s", name, state, f"({detail})" if detail else "")

        while True:
            try:
                item = self.result_queue.get_nowait()
            except (queue.Empty, ValueError, OSError):
                break
            if not item or len(item) < 2:
                continue
            if item[0] == READY_SENTINEL:
                if not self.infer_ready:
                    LOG.info("Inference backend ready")
                self.infer_ready = True
                self.infer_last_activity = time.monotonic()
                sd_notify("READY=1")
                continue
            if item[0] == HEARTBEAT_SENTINEL:
                self.infer_last_activity = time.monotonic()
                continue
            if len(item) < 8:
                continue

            name, gen, seq, result_time, trigger_classes, trigger_count, tracks, max_conf = item[:8]
            self.infer_last_activity = time.monotonic()
            self.infer_pending_since.pop((name, gen), None)
            current_gen = self.cam_generations.get(name, 0)
            if gen == current_gen:
                self.ledger.update(
                    camera=name,
                    session=self.current_session(),
                    tracks=tracks,
                    now_mono=result_time,
                    trigger_classes=trigger_classes,
                )
            self.recorders[name].note_inference(gen, current_gen, item)

        det_cfg = self.cfg.get("detection", {})
        default_interval = float(det_cfg.get("interval", 1.0))

        for name, fq in self.frame_queues.items():
            latest: tuple | None = None
            while True:
                try:
                    latest = fq.get_nowait()
                except (queue.Empty, ValueError, OSError):
                    break
            if latest is None:
                continue

            if len(latest) >= 6:
                cam_name, gen, seq, ts, frame, wall_ts = latest[:6]
            else:
                cam_name, gen, seq, ts, frame = latest[:5]
                wall_ts = None

            if gen < self.cam_generations.get(name, 0):
                continue

            pkt = FramePacket(
                frame=frame,
                timestamp=ts,
                sequence=seq,
                generation=gen,
                captured_at_wall=(float(wall_ts) if wall_ts is not None else None),
            )
            self.cam_last_packet_at[name] = time.monotonic()
            self.recorders[name].step(pkt)
            self.timelapse.maybe_capture(name, pkt)

            cam_interval = float(self.cam_overrides.get(name, {}).get("interval", default_interval))
            last_sent = self.cam_last_infer_sent.get(name, -1e9)
            if self.infer_ready and (ts - last_sent) >= cam_interval:
                self.cam_last_infer_sent[name] = ts
                q_in = self.infer_input_queues.get(name)
                if q_in is not None:
                    put_latest(q_in, (name, gen, seq, ts, frame))
                    self.infer_pending_since[(name, gen)] = time.monotonic()

    def _monitor_health(self) -> None:
        now = time.monotonic()
        health = self.cfg.get("health", {})
        cam_timeout = float(health.get("camera_frame_timeout_seconds", 45))
        infer_timeout = float(health.get("inference_timeout_seconds", 90))
        model_load_timeout = float(health.get("model_load_timeout_seconds", 180))
        max_cam_restarts = int(health.get("max_camera_restarts", 0))

        for name, proc in list(self.cam_procs.items()):
            if self.cam_state.get(name) == "disabled":
                continue
            if not proc.is_alive():
                LOG.warning("Camera worker %s exited (code=%s)", name, proc.exitcode)
                self._stop_camera(name, reason="worker exited", force=True)
                self.cam_restarts[name] = self.cam_restarts.get(name, 0) + 1
                if max_cam_restarts and self.cam_restarts[name] > max_cam_restarts:
                    LOG.error("Camera %s exceeded restart limit (%d); marking failed", name, max_cam_restarts)
                    self.cam_state[name] = "failed"
                else:
                    self.cam_next_start[name] = now + min(30.0, float(self.cam_restarts[name]))
                continue

            if self.cam_state.get(name) == "connected":
                last_pkt = self.cam_last_packet_at.get(name, self.cam_next_start.get(name, now))
                if now - last_pkt > cam_timeout:
                    LOG.warning("Camera %s stalled for >%.0fs; restarting worker", name, cam_timeout)
                    self._stop_camera(name, reason="frame timeout", force=True)
                    self.cam_restarts[name] = self.cam_restarts.get(name, 0) + 1
                    self.cam_next_start[name] = now + 2.0

        for name in self.cfg["cameras"]:
            if name not in self.cam_procs and self.cam_state.get(name) not in {"failed", "disabled"}:
                if now >= self.cam_next_start.get(name, 0.0):
                    self._start_camera(name)

        if self.infer_proc is None:
            if now >= self.infer_next_start:
                self._start_inference()
            return

        if not self.infer_proc.is_alive():
            self._restart_inference(f"process exited with code {self.infer_proc.exitcode}")
            return

        if not self.infer_ready:
            if now - self.infer_last_activity > model_load_timeout:
                self._restart_inference(f"model load exceeded {model_load_timeout:.0f}s")
            return

        active_pending = {
            k: since for k, since in self.infer_pending_since.items()
            if self.cam_state.get(k[0]) == "connected"
        }
        self.infer_pending_since = active_pending

        stale_pending = [k for k, since in self.infer_pending_since.items() if now - since > infer_timeout]
        if stale_pending:
            self._restart_inference(f"no inference output for >{infer_timeout:.0f}s (stalled on {stale_pending[0][0]})")

    def _log_health_summary(self) -> None:
        cams = ", ".join(f"{n}:{self.cam_state.get(n, '?')}" for n in self.cfg["cameras"])
        acct = self.storage.disk_accounting()
        free_gib = acct["disk_free_bytes"] / (1024**3)
        idx_gib = acct["indexed_bytes"] / (1024**3)
        part_gib = acct["partial_bytes"] / (1024**3)
        active_events = sum(1 for r in self.recorders.values() if r.writer is not None)
        LOG.info(
            "Health: infer=%s cameras=[%s] active_events=%d archive=%.2fGiB (partial=%.2fGiB) free=%.2fGiB",
            "ready" if self.infer_ready else "starting",
            cams,
            active_events,
            idx_gib,
            part_gib,
            free_gib,
        )

    def run(self) -> int:
        interval = float(self.cfg.get("health", {}).get("interval_seconds", 30))
        cleanup_thread = threading.Thread(target=self.storage.run, args=(self.stop_event,), daemon=True)
        cleanup_thread.start()
        self.notifier.start()
        self.meshcore_notifier.start()
        last_summary = 0.0

        for name in self.cfg["cameras"]:
            self._start_camera(name)
        self._start_inference()

        try:
            while not self.stop_event.is_set():
                self._drain_queues()
                self._monitor_health()
                self.ledger.expire()
                now = time.monotonic()
                if now - last_summary >= interval:
                    self._log_health_summary()
                    last_summary = now
                self.stop_event.wait(0.05)
        finally:
            self.shutdown()
        return 0

    def shutdown(self) -> None:
        if self.shutdown_started_at is not None:
            return
        self.shutdown_started_at = time.monotonic()
        self.stop_event.set()
        LOG.info("Shutting down Bipod Live...")

        infer_proc = self.infer_proc
        infer_stop = self.infer_stop
        self.infer_proc = None
        self.infer_stop = None
        self.infer_ready = False
        terminate_process(infer_proc, infer_stop, grace_sec=1.0, force_immediately=True)

        for name in list(self.cam_procs.keys()):
            self._stop_camera(name, reason="shutdown", force=True)

        for rec in self.recorders.values():
            rec.close(reason="shutdown")

        self.ledger.flush(reason="shutdown")
        self.notifier.stop()
        self.meshcore_notifier.stop()
        self.storage.cleanup_once()
        self.storage.close()

        for q in (*self.frame_queues.values(), *self.infer_input_queues.values(), self.status_queue, self.result_queue):
            close_mp_queue(q, timeout_sec=0.5)
        LOG.info("Bipod Live stopped cleanly")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Bipod Live v{VERSION}")
    parser.add_argument("-c", "--config", default="config.yaml", help="Path to YAML configuration file")
    parser.add_argument("--log-level", default=None, help="Override logging level")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    faulthandler.enable(all_threads=True)
    args = parse_args(argv)
    cfg_path = resolve_path(args.config)
    cfg = load_config(cfg_path)
    tz_applied = apply_timezone(cfg.get("timezone"))
    validate_config(cfg)

    log_cfg = cfg.get("logging", {})
    level_name = str(args.log_level or log_cfg.get("level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if "file" in log_cfg and log_cfg["file"]:
        from logging.handlers import RotatingFileHandler

        log_path = resolve_path(log_cfg["file"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                log_path,
                maxBytes=int(log_cfg.get("max_bytes", 10_000_000)),
                backupCount=int(log_cfg.get("backup_count", 5)),
                encoding="utf-8",
            )
        )
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s", handlers=handlers, force=True)
    LOG.info("Bipod Live v%s starting (config=%s, tz=%s)", VERSION, cfg_path, tz_applied)

    ctx = mp.get_context("spawn")
    supervisor = Supervisor(cfg, ctx)
    force_exit_timer: threading.Timer | None = None

    def _handle_signal(signum, _frame) -> None:
        nonlocal force_exit_timer
        LOG.info("Received signal %s; requesting shutdown", signum)
        supervisor.stop_event.set()
        if force_exit_timer is None:
            force_exit_timer = threading.Timer(4.0, lambda: os._exit(1))
            force_exit_timer.daemon = True
            force_exit_timer.start()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    try:
        return supervisor.run()
    finally:
        if force_exit_timer is not None:
            force_exit_timer.cancel()


if __name__ == "__main__":
    raise SystemExit(main())
