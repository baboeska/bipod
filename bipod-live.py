#!/usr/bin/env python3
"""Bipod Live v4.31 Audio - supervised multi-camera event recorder (unified backends).


Architecture:
  * One restartable capture process per camera (RTSP/HTTP/OpenCV reconnection,
    optional junk-frame prefilter before IPC).
  * One supervised inference process sharing a single backend detector
    (`ov`, `rtx`, `rknn`, 'vulkan' or `auto`) across all cameras.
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
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

import cv2
import numpy as np
import psutil

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

VERSION = "4.31"

_PERF_PATCHED_V4 = True
SCRIPT_DIR = Path(__file__).resolve().parent
LOG = logging.getLogger("bipod")

READY_SENTINEL = "__BIPOD_READY__"
HEARTBEAT_SENTINEL = "__BIPOD_INFER_HEARTBEAT__"
PERFORMANCE_SENTINEL = "__BIPOD_INFER_PERFORMANCE__"
DEFAULT_TZ_POSIX = "NZST-12NZDT,M9.5.0,M4.1.0/3"
TIMELAPSE_ROOT_NAME = "Bipod_Timelapse"
DEFAULT_FOLDER_ORDER: list[str] = ["label", "date", "camera"]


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


def _format_memory_mib(value: int | None) -> str:
    return "n/a" if value is None else f"{value / (1024**2):.0f}MiB"


def _process_rss_bytes(pid: int | None) -> int | None:
    if pid is None:
        return None
    try:
        return int(psutil.Process(pid).memory_info().rss)
    except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
        return None


def _nvidia_memory_usage() -> tuple[int, int]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        check=True,
        text=True,
        timeout=3.0,
    )
    gpu_rows: list[tuple[int, int]] = []
    for line in result.stdout.splitlines():
        if line.strip():
            fields = line.split(",")
            if len(fields) != 2:
                raise ValueError("nvidia-smi returned malformed GPU memory values")
            gpu_rows.append((int(fields[0].strip()), int(fields[1].strip())))
    if not gpu_rows:
        raise ValueError("nvidia-smi returned no usable GPU memory values")
    return (
        sum(row[0] for row in gpu_rows) * 1024**2,
        sum(row[1] for row in gpu_rows) * 1024**2,
    )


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
    """Read snapshot config supporting both 'snapshots' and 'snapshot' keys."""
    if not isinstance(cfg, dict):
        return {}
    for key in ("snapshots", "snapshot"):
        val = cfg.get(key)
        if isinstance(val, dict):
            return val
    return {}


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


def _submit_jpeg(
    image: np.ndarray,
    final_path: Path,
    quality: int,
    writer: AsyncJpegWriter | None,
) -> bool:
    if writer is not None:
        return writer.submit(image, final_path, quality=quality)
    return _write_plain_jpeg_atomic(image, final_path, quality=quality)


_DISK_USAGE_CACHE: dict[str, tuple[float, object]] = {}
_DISK_USAGE_LOCK = threading.Lock()


def _cached_disk_usage(path: Path, ttl_sec: float = 4.0):
    """Cache shutil.disk_usage() briefly to avoid repeated stat syscalls across cameras."""
    key = str(path.resolve())
    now = time.monotonic()
    with _DISK_USAGE_LOCK:
        entry = _DISK_USAGE_CACHE.get(key)
        if entry is not None and (now - entry[0]) < ttl_sec:
            return entry[1]
    usage = shutil.disk_usage(path)
    with _DISK_USAGE_LOCK:
        _DISK_USAGE_CACHE[key] = (now, usage)
    return usage


# --- BIPOD_EVENT_AUDIO_PATCH_V1 ---
import functools as _functools
import json as _json
import math as _math
import urllib.request as _urllib_request


def _ffmpeg_cfr_mode_args_for_version(version_output: str) -> tuple[str, str]:
    match = re.search(r"\bffmpeg version\s+n?(\d+)\.", version_output)
    if match is None:
        version_line = version_output.splitlines()[0] if version_output.splitlines() else "<empty>"
        raise ValueError(f"Could not determine FFmpeg version from: {version_line!r}")
    return ("-fps_mode", "cfr") if int(match.group(1)) >= 5 else ("-vsync", "cfr")


@_functools.lru_cache(maxsize=1)
def _ffmpeg_cfr_mode_args() -> tuple[str, str]:
    proc = subprocess.run(
        ["ffmpeg", "-version"],
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Could not query FFmpeg version: {(proc.stderr or '').strip()}")
    return _ffmpeg_cfr_mode_args_for_version(proc.stdout)


@dataclass(frozen=True)
class PtsPlan:
    ratio: float
    should_scale: bool
    reason: str
    audio_dur_s: float | None
    video_dur_s: float | None
    target_dur_s: float | None = None
    target_fps: float | None = None


def probe_duration_s(media_path: Path, timeout_s: float = 5.0) -> float | None:
    if not media_path.exists():
        return None
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json", str(media_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        raw = _json.loads(proc.stdout).get("format", {}).get("duration")
        val = float(raw)
        return val if _math.isfinite(val) and val > 0 else None
    except (ValueError, TypeError, _json.JSONDecodeError):
        return None


def _new_audio_capture_temp_path(output_root: Path, camera_name: str, audio_format: str) -> Path:
    temp_root = Path(tempfile.gettempdir()).resolve()
    resolved_output = output_root.resolve()
    try:
        temp_root.relative_to(resolved_output)
    except ValueError:
        pass
    else:
        temp_root = resolved_output.parent
    try:
        temp_root.relative_to(resolved_output)
    except ValueError:
        pass
    else:
        raise OSError("No temporary audio directory is available outside recording.output_dir")

    extension = "pcm" if audio_format == "s16le" else audio_format
    fd, temp_path = tempfile.mkstemp(
        prefix=f"bipod-audio-{safe_name(camera_name)}-",
        suffix=f".{extension}",
        dir=temp_root,
    )
    try:
        os.close(fd)
    except OSError:
        Path(temp_path).unlink(missing_ok=True)
        raise
    return Path(temp_path)


def compute_audio_duration_plan(
    audio_dur_s: float | None,
    video_dur_s: float | None,
    frame_count: int,
    *,
    offset_s: float = 0.0,
) -> PtsPlan:
    if audio_dur_s is None or video_dur_s is None:
        return PtsPlan(1.0, False, "missing_duration", audio_dur_s, video_dur_s)
    if not all(_math.isfinite(value) for value in (audio_dur_s, video_dur_s, offset_s)):
        return PtsPlan(1.0, False, "non_finite_duration", audio_dur_s, video_dur_s)
    if audio_dur_s <= 0 or video_dur_s <= 0:
        return PtsPlan(1.0, False, "invalid_duration", audio_dur_s, video_dur_s)

    target_dur_s = audio_dur_s + offset_s
    if target_dur_s <= 0:
        return PtsPlan(1.0, False, "offset_exceeds_audio_duration", audio_dur_s, video_dur_s)
    if frame_count <= 0:
        return PtsPlan(1.0, False, "missing_video_frames", audio_dur_s, video_dur_s)

    ratio = target_dur_s / video_dur_s
    target_fps = frame_count / target_dur_s
    if not (_math.isfinite(ratio) and _math.isfinite(target_fps)) or target_fps <= 0:
        return PtsPlan(1.0, False, "invalid_target_rate", audio_dur_s, video_dur_s)
    should_scale = not _math.isclose(target_dur_s, video_dur_s, rel_tol=0.0, abs_tol=1e-6)
    reason = "matched_audio_duration" if should_scale else "already_matches"
    return PtsPlan(
        ratio,
        should_scale,
        reason,
        audio_dur_s,
        video_dur_s,
        target_dur_s,
        target_fps,
    )


class EventSidecarAudioCapture:
    """Event-gated HTTP audio sidecar recorder; opens only during active events."""

    def __init__(self, audio_cfg: dict[str, Any], out_path: Path) -> None:
        self.cfg = audio_cfg
        self.out_path = out_path
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        LOG.info("Starting temporary event audio capture")
        self._thread = threading.Thread(target=self._run, name="nvr-audio-rx", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        url = str(self.cfg.get("url", "")).strip()
        if not url:
            return
        timeout = max(1.0, float(self.cfg.get("read_timeout_seconds", 15.0)))
        req = _urllib_request.Request(url, headers={"User-Agent": f"BipodLive/{VERSION}"})
        resp = None
        try:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            resp = _urllib_request.urlopen(req, timeout=timeout)
            with self.out_path.open("wb") as fh:
                LOG.info("Event audio stream connected")
                while not self._stop.is_set():
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    fh.write(chunk)
        except Exception:
            if not self._stop.is_set():
                LOG.warning("Event audio capture failed for %s", url, exc_info=True)
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass

    def stop(self, timeout: float = 2.0) -> Path | None:
        self._stop.set()
        if self._thread is not None:
            read_timeout = max(1.0, float(self.cfg.get("read_timeout_seconds", 15.0)))
            self._thread.join(timeout=max(timeout, read_timeout + 1.0))
            if self._thread.is_alive():
                LOG.warning("Event audio capture is still stopping; waiting for its HTTP read to finish")
                self._thread.join()
            self._thread = None
        if self.out_path.exists():
            size_bytes = self.out_path.stat().st_size
            if size_bytes > 0:
                LOG.info("Temporary event audio capture stopped (%d bytes)", size_bytes)
                return self.out_path
        self.out_path.unlink(missing_ok=True)
        LOG.warning("Event audio capture produced no data for %s", self.out_path)
        return None
# --- end BIPOD_EVENT_AUDIO_PATCH_V1 ---


class RcloneUploader:
    """Uploads completed event files asynchronously without deleting local copies."""

    def __init__(self, cfg: dict[str, Any], output_root: Path) -> None:
        self.enabled = bool(cfg.get("enabled", False))
        self.upload_videos = bool(cfg.get("upload_videos", True))
        self.upload_snapshots = bool(cfg.get("upload_snapshots", True))
        self.output_root = output_root.resolve()
        self.destination = str(cfg.get("destination", "")).strip().rstrip("/")
        self.config_file = (
            resolve_path(cfg["config_file"])
            if cfg.get("config_file") is not None
            else None
        )
        self.upload_timeout_s = max(1.0, float(cfg.get("upload_timeout_seconds", 600)))
        self.shutdown_timeout_s = max(1.0, float(cfg.get("shutdown_timeout_seconds", 30)))
        self._queue: queue.Queue[tuple[Path, str, str]] = queue.Queue(maxsize=256)
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

        if not self.enabled:
            return

        executable = str(cfg.get("executable", "rclone")).strip()
        resolved_executable = shutil.which(executable)
        if resolved_executable is None:
            raise ValueError(f"rclone.enabled is true but executable {executable!r} was not found")
        self.executable = resolved_executable
        self._thread = threading.Thread(target=self._worker, name="rclone-upload", daemon=True)
        self._thread.start()
        LOG.info(
            "rclone uploads enabled: destination=%s videos=%s snapshots=%s",
            self.destination,
            self.upload_videos,
            self.upload_snapshots,
        )

    def enqueue_event(
        self,
        video_path: Path,
        snapshots: list[Path],
    ) -> None:
        if self.upload_videos:
            self.enqueue(video_path, "video")
        if self.upload_snapshots:
            for snapshot in snapshots:
                self.enqueue(snapshot, "event snapshot")

    def enqueue_snapshot(self, snapshot_path: Path) -> None:
        if self.upload_snapshots:
            self.enqueue(snapshot_path, "timelapse snapshot")

    def enqueue(self, source_path: Path, kind: str) -> None:
        if not self.enabled:
            return
        source = source_path.resolve()
        try:
            relative = source.relative_to(self.output_root)
        except ValueError:
            LOG.warning("Skipping rclone upload outside recording.output_dir: %s", source)
            return
        destination = f"{self.destination}/{relative.as_posix()}"
        try:
            self._queue.put_nowait((source, destination, kind))
        except queue.Full:
            LOG.error("rclone upload queue is full; keeping local file without queueing: %s", source)

    def _worker(self) -> None:
        while not self._stopping.is_set() or not self._queue.empty():
            try:
                source, destination, kind = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                deadline = time.monotonic() + 30.0
                while not source.is_file() and time.monotonic() < deadline:
                    time.sleep(0.1)
                if not source.is_file():
                    LOG.warning("rclone upload source did not appear; keeping local state: %s", source)
                    continue

                cmd = [self.executable]
                if self.config_file is not None:
                    cmd.extend(["--config", str(self.config_file)])
                cmd.extend(["copyto", str(source), destination])
                try:
                    proc = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        timeout=self.upload_timeout_s,
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    LOG.warning("rclone upload failed for %s: %s", source, exc)
                    continue
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "").strip()[-1000:]
                    LOG.warning("rclone upload failed for %s: %s", source, detail or "unknown error")
                    continue
                if kind == "video":
                    LOG.info("rclone uploaded %s to %s", source, destination)
                else:
                    LOG.debug("rclone uploaded %s to %s (%s)", source, destination, kind)
            finally:
                self._queue.task_done()

    def close(self) -> None:
        if self._thread is None:
            return
        self._stopping.set()
        self._thread.join(timeout=self.shutdown_timeout_s)
        if self._thread.is_alive():
            LOG.warning(
                "rclone shutdown timed out with %d queued upload(s); local files are retained",
                self._queue.qsize(),
            )
        self._thread = None


class AsyncJpegWriter:
    """Background worker for plain-JPEG snapshot and timelapse encoding/writes."""

    def __init__(self, maxsize: int = 128) -> None:
        self._q: queue.Queue[tuple[np.ndarray, Path, int]] = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="jpeg-io", daemon=True)
        self._thread.start()

    def submit(self, image: np.ndarray, final_path: Path, quality: int = 85) -> bool:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return False
        if self._thread is None:
            return _write_plain_jpeg_atomic(image, final_path, quality=quality)
        # Copy only when submitting an image that will be written asynchronously.
        item = (image.copy(), final_path, int(quality))
        try:
            self._q.put_nowait(item)
            return True
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(item)
                return True
            except queue.Full:
                return _write_plain_jpeg_atomic(image, final_path, quality=quality)

    def _run(self) -> None:
        while not self._stop.is_set() or not self._q.empty():
            try:
                img, path, q = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                _write_plain_jpeg_atomic(img, path, quality=q)
            except Exception:
                LOG.debug("Async JPEG write failed for %s", path, exc_info=True)

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None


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
            if aud_map.get("enabled") and not str(aud_map.get("url") or "").strip():
                raise ValueError(f"Camera {name!r} audio.url is required when audio.enabled is true")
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
                        jpg = bytes(self._buf[start : end + 2])
                        del self._buf[: end + 2]
                        arr = np.frombuffer(jpg, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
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
        self._buf.clear()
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
    cv2.setNumThreads(1)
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
    open_failures = 0
    cap = None
    stream_size: tuple[int, int] | None = None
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
                source_kind = "HTTP MJPEG" if is_http else "RTSP/FFmpeg" if is_rtsp else "OpenCV"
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
                    open_failures += 1
                    retry_detail = f", retry_in={delay:.1f}s" if reconnect_enabled else ""
                    put_latest(
                        status,
                        (
                            name,
                            generation,
                            "disconnected",
                            f"{source_kind} open failed (attempt={open_failures}{retry_detail})",
                        ),
                    )
                    if not reconnect_enabled:
                        put_latest(status, (name, generation, "disabled", "automatic reconnection disabled"))
                        stop_event.wait()
                        break
                    if stop_event.wait(delay):
                        break
                    delay = min(maximum, delay * multiplier)
                    continue

                generation += 1
                open_failures = 0
                failed = 0
                last_change = time.monotonic()
                last_sig = None
                stream_size = None
                connected_at = time.monotonic()
                put_latest(status, (name, generation, "connected", f"generation={generation}"))

            restart_worker = False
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
                frame_size = (int(frame.shape[1]), int(frame.shape[0]))
                if stream_size is None:
                    stream_size = frame_size
                elif frame_size != stream_size:
                    reason = (
                        f"resolution changed from {stream_size[0]}x{stream_size[1]} "
                        f"to {frame_size[0]}x{frame_size[1]}"
                    )
                    restart_worker = True
                    ok = False

                small_64: np.ndarray | None = None
                if ok and (frozen_timeout > 0 or junk_enabled):
                    small_64 = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA)

                if ok and frozen_timeout > 0 and small_64 is not None:
                    signature = hash(small_64[::2, ::2].tobytes())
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
                    # JPEG-encode before queuing: a raw numpy frame is
                    # ~1 MB and blocks the supervisor's get_nowait() in
                    # _recv for tens of seconds.  JPEG bytes are ~10x
                    # smaller.  The supervisor decodes back to numpy.
                    _enc_ok, _jpg = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85]
                    )
                    if _enc_ok:
                        put_latest(
                            output,
                            (name, generation, sequence, now,
                             _jpg.tobytes(), wall_now, frame.shape),
                        )
                    if now - connected_at >= stable_reset:
                        delay = initial
                    continue

            put_latest(status, (name, generation, "disconnected", reason))
            try:
                cap.release()
            except Exception:
                pass
            cap = None
            if restart_worker:
                LOG.warning("Camera %s: %s; restarting capture worker", name, reason)
                break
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


# Perf: cached tile geometries keyed by (work_h, work_w, tile_size, overlap, target_sz).
_TILE_GEOM_CACHE: dict[tuple[int, int, int, int, int], list[tuple[int, int, int, int, float, float, bool]]] = {}


def _make_tile_geometry(
    work_h: int, work_w: int, tile_size: int, overlap: int, target_sz: int,
) -> list[tuple[int, int, int, int, float, float, bool]]:
    """Return cached (ox, oy, th, tw, tsx_ratio, tsy_ratio, needs_resize) tuples.

    Ratios are th/target_sz and tw/target_sz; multiply by cap_scale in the caller.
    """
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
    preserve_aspect: bool = False,
) -> list[tuple[int, int, float, float, np.ndarray]]:
    """Return `(ox, oy, scale_x, scale_y, img_bgr)` batches for `detector.predict_bgr`."""
    orig_h, orig_w = frame.shape[:2]
    mode = _normalize_frame_mode(frame_mode, "auto")
    # Perf #7: allow caller to pre-supply target_sz to skip re-resolution
    target_sz = int(target_sz) if target_sz and int(target_sz) > 0 else _resolve_target_infer_size(imgsz, tile_size)
    t_size = int(tile_size) if int(tile_size) > 0 else target_sz
    t_overlap = max(0, int(tile_overlap))
    max_dim_cap = max(0, int(auto_max))

    # RKNN owns resizing/letterboxing for fixed-shape models.
    # Preserve source dimensions so the backend can maintain aspect ratio.
    if preserve_aspect and mode == "resize":
        return [(0, 0, 1.0, 1.0, frame)]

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

    # Perf #4: skip resize when already at target size
    if wh == target_sz and ww == target_sz:
        return [(0, 0, cap_scale_x, cap_scale_y, work_frame)]

    if mode == "resize" or (wh != target_sz or ww != target_sz):
        interp = cv2.INTER_AREA if (target_sz < ww or target_sz < wh) else cv2.INTER_LINEAR
        resized = cv2.resize(work_frame, (target_sz, target_sz), interpolation=interp)
        sx = (float(ww) / float(target_sz)) * cap_scale_x
        sy = (float(wh) / float(target_sz)) * cap_scale_y
        return [(0, 0, sx, sy, resized)]

    return [(0, 0, cap_scale_x, cap_scale_y, work_frame)]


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

        cam_anchors = self.anchors.setdefault(cam_name, [])
        # Perf #5: only allocate a new list when there is something to prune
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
                "first_seen": now_ts,
            }
            return False

        if state["confirmed_moving"]:
            return True

        start_cx = 0.5 * (float(state["start_xyxy"][0]) + float(state["start_xyxy"][2]))
        curr_cx = 0.5 * (float(xyxy[0]) + float(xyxy[2]))
        start_cy = 0.5 * (float(state["start_xyxy"][1]) + float(state["start_xyxy"][3]))
        curr_cy = 0.5 * (float(xyxy[1]) + float(xyxy[3]))

        dist = ((curr_cx - start_cx) ** 2 + (curr_cy - start_cy) ** 2) ** 0.5
        # Perf #5: min_move_px precomputed once per (cam, frame_width)
        _min_move_key = (cam_name, int(frame_width))
        _min_move_px = self._min_move_px_cache.get(_min_move_key)
        if _min_move_px is None:
            _min_move_px = max(1, int(frame_width)) * self.min_move_ratio
            self._min_move_px_cache[_min_move_key] = _min_move_px
        if dist >= _min_move_px:
            state["confirmed_moving"] = True
            return True

        if (now_ts - state["first_seen"]) > self.hold_sec and self._iou(xyxy, state["start_xyxy"]) >= self.iou_thresh:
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


# Perf: caches that persist for the life of the inference process.
# Config is immutable at runtime, so these never need invalidation.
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

    # Perf: policy token sets are cached; only class tokens need a lookup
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
    _root = logging.getLogger()
    _root.setLevel(getattr(logging, str(det_cfg.get("log_level", "INFO")).upper(), logging.INFO))
    _handler = logging.StreamHandler()
    _handler.setFormatter(LocalTimeFormatter("%(asctime)s %(levelname)s %(processName)s %(message)s"))
    _root.handlers.clear()
    _root.addHandler(_handler)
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
                    self._debug_updates = 0

                def update(self, detections: sv.Detections) -> sv.Detections:
                    self._debug_updates += 1

                    input_count = len(detections)
                    input_conf = (
                        np.asarray(detections.confidence).round(3).tolist()
                        if detections.confidence is not None else []
                    )
                    input_boxes = (
                        np.asarray(detections.xyxy).round(1).tolist()
                        if input_count else []
                    )

                    if hasattr(self._tracker, "update_with_detections"):
                        result = self._tracker.update_with_detections(detections)
                    else:
                        result = self._tracker.update(detections)

                    output_count = len(result)
                    output_ids = (
                        np.asarray(result.tracker_id).tolist()
                        if getattr(result, "tracker_id", None) is not None else []
                    )

                    # Log the first 30 updates, then only updates containing detections.
                    if self._debug_updates <= 30 or input_count > 0 or output_count > 0:
                        LOG.debug(
                            "[BYTETRACK DEBUG] update=%d input=%d conf=%s "
                            "boxes=%s output=%d tracker_ids=%s",
                            self._debug_updates,
                            input_count,
                            input_conf,
                            input_boxes,
                            output_count,
                            output_ids,
                        )

                    return result

            _ByteTrackTracker = _SvByteTrackAdapter




        backend_choice = str(det_cfg.get("backend", "auto")).lower()
        default_tile_size = int(det_cfg.get("tile_size", 640))
        detector = _build_live_backend(
            backend_choice=backend_choice,
            model_path=model_path,
            device=device,
            tile_size=default_tile_size,
        )
        # BIPOD_RKNN_FIXED_SHAPE_PATCH_V1: RKNN (and similar fixed-shape NPU backends) compile for one
        # input size. Mutating detector.input_size after load does not re-init the
        # NPU session and yields empty detections. Lock the effective size to
        # whatever the backend loaded.
        _detector_name = type(detector).__name__.lower()
        _is_rtx_backend = (
            backend_choice == "rtx"
            or "rtx" in _detector_name
            or "rfdetr" in type(detector).__module__.lower()
        )
        _is_fixed_shape_backend = (
            backend_choice == "rknn"
            or _detector_name.startswith("rknn")
            or "rknn" in _detector_name
        )
        _fixed_input_sz = int(getattr(detector, "input_size", 0) or 0)
        if _fixed_input_sz <= 0:
            _fixed_input_sz = max(32, default_tile_size)
        if _is_fixed_shape_backend:
            LOG.info(
                "Fixed-shape backend (%s): locking inference input_size=%d "
                "(runtime retarget disabled)",
                type(detector).__name__,
                _fixed_input_sz,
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
        # Perf #2: class-id → name mapping is stable per detector; persist across frames
        id_to_name_persistent: dict[int, str] = {}
        last_heartbeat = time.monotonic()
        rr_names = list(input_queues.keys())
        rr_idx = 0

        perf_interval_sec = max(
            0.0, float(det_cfg.get("performance_log_interval_sec", 60.0) or 0.0)
        )
        perf_stats: dict[str, dict[str, float]] = {}
        if _is_rtx_backend and perf_interval_sec > 0.0:
            LOG.info(
                "RTX frame handoff profiling enabled (interval=%.1fs)",
                perf_interval_sec,
            )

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
                        break
                    except (queue.Empty, ValueError, OSError):
                        continue

            if packet is None:
                now = time.monotonic()
                if now - last_heartbeat >= 5.0:
                    put_latest(output_queue, (HEARTBEAT_SENTINEL, now))
                    last_heartbeat = now
                stop_event.wait(0.02)
                continue

            name, generation, sequence, timestamp, frame = packet[:5]
            queue_handoff_ms: float | None = None
            frame_payload_bytes = int(frame.nbytes)
            source_jpeg_bytes = 0
            if len(packet) >= 8 and packet[5] is not None:
                queue_handoff_ms = max(
                    0.0, (time.monotonic() - float(packet[5])) * 1000.0
                )
                frame_payload_bytes = int(packet[6])
                source_jpeg_bytes = int(packet[7])
            frame_started = time.perf_counter()
            cam_det = cam_overrides.get(name, {})
            conf_floor = float(det_cfg.get("confidence_floor", 0.25))
            conf_thresh = max(
                conf_floor,
                float(cam_det.get("confidence", det_cfg.get("confidence", 0.4))),
            )
            default_frame_mode = _normalize_frame_mode(det_cfg.get("frame_mode"), "auto")
            frame_mode = _normalize_frame_mode(cam_det.get("frame_mode"), default_frame_mode)
            default_auto_max = max(0, int(det_cfg.get("auto_max", 0) or 0))
            auto_max = max(0, int(cam_det.get("auto_max", default_auto_max) or 0))
            default_imgsz = int(det_cfg.get("imgsz", 0) or 0)
            imgsz = int(cam_det.get("imgsz", default_imgsz) or 0)
            raw_tile = cam_det.get("tile_size", default_tile_size)
            tile_size = int(raw_tile) if raw_tile is not None else 0
            tile_overlap = int(cam_det.get("tile_overlap", det_cfg.get("tile_overlap", 128)))
            effective_target_sz = _resolve_target_infer_size(imgsz, tile_size)
            if _is_fixed_shape_backend:
                # BIPOD_RKNN_FIXED_SHAPE_PATCH_V1: always feed the size the .rknn was loaded with.
                effective_target_sz = _fixed_input_sz
            elif (
                hasattr(detector, "input_size")
                and int(getattr(detector, "input_size", 0) or 0) != effective_target_sz
            ):
                # Soft backends (ov/rtx/vulkan) may accept dynamic retarget.
                try:
                    detector.input_size = effective_target_sz
                except Exception:
                    pass

            has_cam_allow = "classes" in cam_det and cam_det.get("classes") is not None
            cam_allow_raw = cam_det.get("classes") or [] if has_cam_allow else []
            global_allow_raw = det_cfg.get("classes") or []
            global_exclude_raw = (
                det_cfg.get("exclude")
                if det_cfg.get("exclude") is not None
                else (det_cfg.get("exclude_classes") or [])
            )
            cam_exclude_raw = (
                cam_det.get("exclude")
                if cam_det.get("exclude") is not None
                else (cam_det.get("exclude_classes") or [])
            )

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
                preserve_aspect=_is_fixed_shape_backend,
            )
            prepare_ms = (time.perf_counter() - stage_started) * 1000.0

            backend_ms = 0.0
            for ox, oy, sx, sy, batch_img in batches:
                backend_started = time.perf_counter()
                # BIPOD_RKNN_FIXED_SHAPE_PATCH_V1: rknnlite / RKNN often require C-contiguous uint8; tile views are not.
                if not batch_img.flags["C_CONTIGUOUS"]:
                    batch_img = np.ascontiguousarray(batch_img)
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
            # Perf #2: reuse the persistent id→name map; update only with new mappings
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
                    # Perf #2: only write mappings whose value actually changed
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
                        "handoff_samples": 0.0,
                        "handoff_ms": 0.0,
                        "frame_payload_bytes": 0.0,
                        "source_jpeg_bytes": 0.0,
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
                if _is_rtx_backend and queue_handoff_ms is not None:
                    stats["handoff_samples"] += 1.0
                    stats["handoff_ms"] += queue_handoff_ms
                    stats["frame_payload_bytes"] += frame_payload_bytes
                    stats["source_jpeg_bytes"] += source_jpeg_bytes

                elapsed = now_perf - stats["window_start"]
                if elapsed >= perf_interval_sec and stats["frames"] > 0:
                    count = stats["frames"]
                    avg = lambda key: stats[key] / count
                    performance_summary = (
                        "Performance %s: %.1f fps | frames=%d tiles/frame=%.2f "
                        "detections/frame=%.2f tracks/frame=%.2f | avg ms/frame "
                        "prepare=%.1f backend=%.1f merge_nms=%.1f policy=%.1f "
                        "tracking=%.1f total=%.1f delivery=%.1f"
                    ) % (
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
                    try:
                        output_queue.put_nowait((PERFORMANCE_SENTINEL, performance_summary))
                    except (queue.Full, OSError, ValueError):
                        LOG.debug("Inference performance summary queue full; dropping %s", name)
                    handoff_samples = stats["handoff_samples"]
                    if _is_rtx_backend and handoff_samples > 0:
                        ipc_summary = (
                            "RTX frame IPC %s: enqueue_to_dequeue=%.1fms "
                            "raw_frame=%.2fMiB source_jpeg=%.1fKiB"
                        ) % (
                            name,
                            stats["handoff_ms"] / handoff_samples,
                            stats["frame_payload_bytes"] / handoff_samples / (1024**2),
                            stats["source_jpeg_bytes"] / handoff_samples / 1024,
                        )
                        try:
                            output_queue.put_nowait((PERFORMANCE_SENTINEL, ipc_summary))
                        except (queue.Full, OSError, ValueError):
                            LOG.debug("Inference IPC summary queue full; dropping %s", name)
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
                        "handoff_samples": 0.0,
                        "handoff_ms": 0.0,
                        "frame_payload_bytes": 0.0,
                        "source_jpeg_bytes": 0.0,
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
        self.transport = str(tcfg.get("transport") or "serial").strip().lower()
        self.port = str(tcfg.get("port") or "").strip() or None
        self.host = str(tcfg.get("host") or "").strip() or None
        self.tcp_port = int(tcfg.get("tcp_port", 4403))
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
        use_tcp = self.transport == "tcp"
        try:
            import meshtastic
            if use_tcp:
                import meshtastic.tcp_interface
            else:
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
                        if use_tcp:
                            host = self.host or self.port or "127.0.0.1"
                            LOG.info("Connecting to Meshtastic node (tcp=%s:%d)", host, self.tcp_port)
                            iface = meshtastic.tcp_interface.TCPInterface(
                                hostname=host,
                                portNumber=self.tcp_port,
                            )
                        else:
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
        self.classes = {
            str(c).strip().lower()
            for c in (mcfg.get("classes") or ["person"])
            if str(c).strip()
        }
        self.cooldown = max(5.0, float(mcfg.get("cooldown_seconds", 60.0)))
        self.prefix = str(mcfg.get("prefix", "Bipod")).strip() or "Bipod"
        if self.enabled:
            if self.transport not in {"serial", "ble", "tcp"}:
                raise ValueError("meshcore.transport must be one of: serial, ble, tcp")
            if self.transport in {"ble", "tcp"} and not self.port:
                raise ValueError(f"meshcore.port is required when transport is {self.transport!r}")
            if self.transport == "tcp" and not 1 <= self.tcp_port <= 65535:
                raise ValueError("meshcore.tcp_port must be between 1 and 65535")
            if self.recipient is None and self.channel_index < 0:
                raise ValueError("meshcore.channel_index must be >= 0")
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
        normalized_class = str(class_name or "").strip().lower()
        if not normalized_class or (self.classes and normalized_class not in self.classes):
            return
        now = time.monotonic()
        if now - self._last_sent.get(camera, 0.0) < self.cooldown:
            return
        msg = f"{self.prefix}: {normalized_class} on {camera} (#{track_id}) @ {time.strftime('%H:%M:%S')}"
        try:
            self._q.put_nowait(msg)
        except queue.Full:
            LOG.warning("MeshCore notification queue is full; dropping alert for %s on %s", normalized_class, camera)
            return
        self._last_sent[camera] = now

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


class TrackNotifier(Protocol):
    def notify(self, camera: str, class_name: str, track_id: int) -> None: ...


class CompositeNotifier:
    def __init__(self, *notifiers: TrackNotifier) -> None:
        self.notifiers = notifiers

    def notify(self, camera: str, class_name: str, track_id: int) -> None:
        for notifier in self.notifiers:
            notifier.notify(camera, class_name, track_id)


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
        notifier: TrackNotifier | None = None,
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
        # Perf #6: nothing to record — skip now_iso() syscall + format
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

    def disk_accounting(self) -> dict[str, int]:
        with self.lock:
            row = self.db.execute("SELECT COALESCE(SUM(size), 0) FROM events").fetchone()
            indexed_bytes = int(row[0] or 0)
        partial_bytes = 0
        audio_bytes = 0
        try:
            for p in self.output.glob("**/*.partial.mp4"):
                try:
                    partial_bytes += p.stat().st_size
                except OSError:
                    pass
        except OSError:
            pass
        try:
            for p in self.output.glob("**/*.audio.*"):
                try:
                    if p.is_file():
                        audio_bytes += p.stat().st_size
                except OSError:
                    pass
        except OSError:
            pass
        try:
            free_bytes = shutil.disk_usage(self.output).free
        except OSError:
            free_bytes = 0
        return {
            "indexed_bytes": indexed_bytes,
            "partial_bytes": partial_bytes,
            "audio_bytes": audio_bytes,
            "total_archive_bytes": indexed_bytes + partial_bytes + audio_bytes,
            "disk_free_bytes": free_bytes,
        }

    @staticmethod
    def _event_audio_sidecars(video_path: Path) -> list[Path]:
        sidecars = set(video_path.parent.glob(f"{video_path.stem}.audio.*"))
        sidecars.update(video_path.parent.glob(f"{video_path.stem}.*.audio.*"))
        return sorted(path for path in sidecars if path.is_file())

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
                acct = self.disk_accounting()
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
                        audio_bytes = 0
                        for sidecar in self._event_audio_sidecars(ev_path):
                            try:
                                sidecar_size = sidecar.stat().st_size
                                sidecar.unlink(missing_ok=True)
                                audio_bytes += sidecar_size
                            except FileNotFoundError:
                                pass
                        ev_path.unlink(missing_ok=True)
                        tracks_dir = ev_path.parent / f"{ev_path.stem}_tracks"
                        if tracks_dir.is_dir():
                            shutil.rmtree(tracks_dir, ignore_errors=True)
                        self.db.execute("DELETE FROM events WHERE id=?", (event_id,))
                        indexed_usage = max(0, indexed_usage - int(size))
                        total_usage = max(0, total_usage - int(size) - audio_bytes)
                        free += int(size) + audio_bytes
                        LOG.info(
                            "Removed oldest archive event %s (video=%d audio=%d bytes)",
                            event_id,
                            size,
                            audio_bytes,
                        )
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
        jpeg_writer: AsyncJpegWriter | None = None,
        rclone_uploader: RcloneUploader | None = None,
    ):
        self.name = name
        self.cfg = cfg
        self.output = output
        self.storage = storage
        self.ledger = ledger
        self.session_provider = session_provider
        self.jpeg_writer = jpeg_writer
        self.rclone_uploader = rclone_uploader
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
        cam_cfg = cfg.get("cameras", {}).get(name, {})
        self.audio_cfg = (
            cam_cfg.get("audio")
            if isinstance(cam_cfg, dict) and isinstance(cam_cfg.get("audio"), dict)
            else None
        )
        self.audio_capture: EventSidecarAudioCapture | None = None
        self.audio_tmp: Path | None = None
        self.frames_written: int = 0
        self.writer: cv2.VideoWriter | None = None
        self.tmp: Path | None = None
        self.final: Path | None = None
        self.event_id: str | None = None
        self.event_stamp = ""
        self.event_day = ""
        self.event_start = 0.0
        self.event_start_iso = ""
        self.last_written = -1.0
        self.last_frame_at = 0.0
        self.stream_size: tuple[int, int] | None = None
        self.resolution_changed: bool = False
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
            free_bytes = _cached_disk_usage(self.output).free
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
        try:
            fourcc = cv2.VideoWriter_fourcc(*str(self.rec.get("fourcc", "mp4v")))
            fps = float(self.rec.get("fps", 15))
            writer = cv2.VideoWriter(str(self.tmp), fourcc, fps, (w, h))
        except Exception as exc:
            self.error_count += 1
            self.last_error = str(exc)
            self.tmp = self.final = self.event_id = None
            LOG.exception("Could not initialize video writer for %s", self.name)
            return

        if not writer.isOpened():
            self.error_count += 1
            self.last_error = "VideoWriter did not open"
            try:
                writer.release()
            except Exception:
                pass
            if self.tmp is not None:
                self.tmp.unlink(missing_ok=True)
            self.tmp = self.final = self.event_id = None
            LOG.error("Video writer did not open for %s", self.name)
            return

        self.writer = writer
        self.event_start = packet.timestamp
        self.event_start_iso = now_iso()
        self.last_written = -1.0
        self.last_disk_check = packet.timestamp
        self._best_track_candidates.clear()
        self.frames_written = 0
        self.audio_capture = None
        self.audio_tmp = None
        if self.audio_cfg and self.audio_cfg.get("enabled") and self.audio_cfg.get("url") and self.tmp is not None:
            fmt = str(self.audio_cfg.get("format", "wav")).strip().lower()
            try:
                self.audio_tmp = _new_audio_capture_temp_path(self.output, self.name, fmt)
            except OSError:
                LOG.warning("Could not create temporary audio capture for %s", self.name, exc_info=True)
            else:
                self.audio_capture = EventSidecarAudioCapture(self.audio_cfg, self.audio_tmp)
                self.audio_capture.start()

        cutoff = packet.timestamp - self.pre_seconds
        pre_packets = [item for item in self.buffer if item.timestamp >= cutoff]
        if not pre_packets and self.buffer:
            pre_packets = [self.buffer[-1]]
        for item in pre_packets:
            self._write_frame(item)

        LOG.info("Recording event %s on %s -> %s", self.event_id, self.name, self.final)

    def _write_frame(self, item: FramePacket) -> None:
        if self.writer is None:
            return
        if item.timestamp <= self.last_written:
            return
        try:
            self.writer.write(item.frame)
            self.frames_written += 1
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

        for tid, cls_name, conf_val, box_xyxy, _should_fire in track_details:
            if int(tid) < 0:
                continue
            try:
                conf_f = float(conf_val)
            except (TypeError, ValueError):
                conf_f = 0.0
            prev = self._best_track_candidates.get(int(tid))
            if prev is None or conf_f > float(prev.get("confidence", -1.0)):
                self._best_track_candidates[int(tid)] = {
                    "track_id": int(tid),
                    "class_name": str(cls_name or "unknown"),
                    "confidence": conf_f,
                    "xyxy": list(box_xyxy) if box_xyxy else [],
                    "packet": matched_pkt,
                    "frame_ts": float(matched_pkt.timestamp),
                    "frame_wall_ts": (
                        float(matched_pkt.captured_at_wall)
                        if matched_pkt.captured_at_wall is not None
                        else None
                    ),
                }

    def _export_best_track_snapshots(self, final_path: Path) -> list[Path]:
        """Export highest-probability per-track plain JPEG snapshots next to the event video."""
        if not self._best_track_candidates:
            return []
        snap_cfg = _get_snapshot_cfg(self.cfg)
        cam_cfg = self.cfg.get("cameras", {}).get(self.name)
        cam_cfg = cam_cfg if isinstance(cam_cfg, dict) else {}

        cam_snap = cam_cfg.get("snapshots")
        if not isinstance(cam_snap, dict):
            cam_snap = cam_cfg.get("snapshot")
        cam_snap = cam_snap if isinstance(cam_snap, dict) else {}

        default_enabled = snap_cfg.get("enabled", True)
        enabled = bool(cam_snap.get("enabled", default_enabled))
        if not enabled:
            return []

        raw_mode = cam_snap.get(
            "mode",
            snap_cfg.get("mode", "crop"),
        )
        mode = str(raw_mode or "crop").strip().lower()
        if mode in {"full_frame", "full"}:
            mode = "full"

        padding = float(
            cam_snap.get(
                "crop_padding",
                snap_cfg.get("crop_padding", 0.15),
            )
        )
        min_conf = float(
            cam_snap.get(
                "min_confidence",
                snap_cfg.get("min_confidence", 0.0),
            )
        )
        quality = int(
            cam_snap.get(
                "jpeg_quality",
                snap_cfg.get("jpeg_quality", 85),
            )
        )

        snap_dir = final_path.parent
        exported_count = 0
        exported_paths: list[Path] = []

        for tid, cand in sorted(self._best_track_candidates.items()):
            conf_f = float(cand.get("confidence", 0.0) or 0.0)
            if conf_f < min_conf:
                continue
            pkt = cand.get("packet")
            full_frame = pkt.frame if pkt is not None else cand.get("frame")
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
            written = _submit_jpeg(
                out_img,
                snap_dir / snap_name,
                quality,
                self.jpeg_writer,
            )
            if written:
                exported_count += 1
                exported_paths.append(snap_dir / snap_name)

        if exported_count > 0:
            LOG.info("Exported %d track JPEG snapshot(s) to %s", exported_count, snap_dir)
        return exported_paths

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
        audio_sidecar = self.audio_capture.stop() if self.audio_capture is not None else None
        self.audio_capture = None
        self.audio_tmp = None
        audio_muxed = False
        measured_dur = max(0.0, end_mono - start_mono)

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
                duration = round(measured_dur, 2)
                if audio_sidecar is not None and shutil.which("ffmpeg"):
                    final, mux_dur, plan, audio_muxed = self._mux_sidecar_audio(
                        final, audio_sidecar, measured_dur, self.frames_written
                    )
                    if mux_dur is not None:
                        duration = round(mux_dur, 2)
                    LOG.info(
                        "Audio mux %s: reason=%s ratio=%.3f output_fps=%s",
                        self.name,
                        plan.reason,
                        plan.ratio,
                        f"{plan.target_fps:.3f}" if plan.target_fps is not None else "unchanged",
                    )
                    if not audio_muxed:
                        LOG.warning(
                            "Audio mux failed for %s; temporary captured audio will be discarded",
                            self.name,
                        )
                elif audio_sidecar is not None:
                    LOG.warning(
                        "Skipping audio mux for %s: ffmpeg was not found; temporary captured audio "
                        "will be discarded",
                        self.name,
                    )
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
                snapshots = self._export_best_track_snapshots(final_path=final)
                if self.rclone_uploader is not None:
                    self.rclone_uploader.enqueue_event(
                        final,
                        snapshots,
                    )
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
        if audio_sidecar is not None:
            try:
                audio_sidecar.unlink(missing_ok=True)
            except OSError:
                LOG.exception("Could not remove temporary event audio capture %s", audio_sidecar)

        self.active_classes.clear()
        self.peak_confidence = 0.0
        self.primary_track_id = 0
        self._best_track_candidates.clear()


    def _mux_sidecar_audio(
        self,
        video_mp4: Path,
        audio_path: Path,
        measured_video_dur_s: float,
        frame_count: int,
    ) -> tuple[Path, float | None, PtsPlan, bool]:
        aud = self.audio_cfg or {}
        fmt = str(aud.get("format", "wav")).strip().lower()
        sample_rate = int(aud.get("sample_rate", 16000))
        channels = int(aud.get("channels", 1))
        offset_s = float(aud.get("offset_s", 0.0))
        bitrate = str(aud.get("bitrate", "64k"))
        audio_dur_s = probe_duration_s(audio_path)
        if audio_dur_s is None and fmt == "s16le" and audio_path.exists():
            bytes_per_sec = max(1, sample_rate * channels * 2)
            audio_dur_s = audio_path.stat().st_size / bytes_per_sec

        video_dur_s = probe_duration_s(video_mp4)
        if video_dur_s is None and frame_count > 0:
            try:
                source_fps = float(self.rec.get("fps", 15))
            except (TypeError, ValueError):
                source_fps = 0.0
            if source_fps > 0 and _math.isfinite(source_fps):
                video_dur_s = frame_count / source_fps
        if video_dur_s is None and measured_video_dur_s > 0:
            video_dur_s = measured_video_dur_s

        plan = compute_audio_duration_plan(
            audio_dur_s,
            video_dur_s,
            frame_count,
            offset_s=offset_s,
        )

        mux_tmp = video_mp4.with_name(f".{video_mp4.stem}.mux.mp4")
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-i", str(video_mp4)]
        if fmt == "s16le":
            cmd += ["-f", "s16le", "-ar", str(sample_rate), "-ac", str(channels)]
        else:
            cmd += ["-f", fmt]
        cmd += ["-i", str(audio_path)]

        if offset_s > 0:
            cmd += ["-af", f"adelay={offset_s * 1000:.3f}:all=1"]
        elif offset_s < 0:
            cmd += ["-af", f"atrim=start={abs(offset_s):.6f},asetpts=PTS-STARTPTS"]

        if plan.should_scale:
            cmd += [
                "-filter_complex", f"[0:v]setpts=PTS*{plan.ratio:.9f}[v]",
                "-map", "[v]", "-map", "1:a:0",
                "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
                "-r", f"{plan.target_fps:.9f}",
                *_ffmpeg_cfr_mode_args(),
            ]
        else:
            cmd += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy"]

        if plan.target_dur_s is not None:
            cmd += ["-t", f"{plan.target_dur_s:.6f}"]
        cmd += ["-c:a", "aac", "-b:a", bitrate, "-movflags", "+faststart", str(mux_tmp)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0)
            if proc.returncode == 0 and mux_tmp.exists() and mux_tmp.stat().st_size > 0:
                os.replace(mux_tmp, video_mp4)
                return video_mp4, probe_duration_s(video_mp4), plan, True
            LOG.warning("FFmpeg mux failed for %s: %s", self.name, (proc.stderr or "").strip())
        except Exception as exc:
            LOG.warning("FFmpeg mux error for %s: %s", self.name, exc)
        finally:
            mux_tmp.unlink(missing_ok=True)
            try:
                audio_path.unlink(missing_ok=True)
            except OSError:
                LOG.exception("Could not remove temporary event audio capture %s", audio_path)
        return video_mp4, None, plan, False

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
                    if _cached_disk_usage(self.output).free < self.storage.min_free:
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
        jpeg_writer: AsyncJpegWriter | None = None,
        rclone_uploader: RcloneUploader | None = None,
    ) -> None:
        self.cfg = cfg
        self.output_root = output_root
        self.tl_cfg = cfg.get("timelapse", {}) if isinstance(cfg.get("timelapse"), dict) else {}
        self.cam_overrides = cam_timelapse_overrides or {}
        self.global_enabled = bool(self.tl_cfg.get("enabled", False))
        self.default_interval = max(2.0, float(self.tl_cfg.get("interval_seconds", 300.0)))
        self.default_quality = max(1, min(100, int(self.tl_cfg.get("jpeg_quality", 85))))
        self.min_free_gb = max(0.0, float(self.tl_cfg.get("min_free_disk_gb", 5.0)))
        self.jpeg_writer = jpeg_writer
        self.rclone_uploader = rclone_uploader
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
            free_gb = _cached_disk_usage(self.output_root).free / (1024**3)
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
        written = _submit_jpeg(packet.frame, final_path, quality, self.jpeg_writer)
        if written:
            if self.rclone_uploader is not None:
                self.rclone_uploader.enqueue_snapshot(final_path)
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
        self.restart_requested = False
        self.shutdown_started_at: float | None = None
        self.session_no = 1
        self._session_lock = threading.Lock()
        self.output = resolve_path(cfg.get("recording", {}).get("output_dir", "Bipod_Events"))
        self.output.mkdir(parents=True, exist_ok=True)
        rclone_cfg = cfg.get("rclone", {})
        self.rclone_uploader = RcloneUploader(
            rclone_cfg if isinstance(rclone_cfg, dict) else {},
            self.output,
        )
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
            notifier=CompositeNotifier(self.notifier, self.meshcore_notifier),
        )

        self.frame_queues: dict[str, mp.Queue] = {}
        self.infer_input_queues: dict[str, mp.Queue] = {}
        self.status_queues: dict[str, mp.Queue] = {}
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
                "exclude_classes",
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

        self.jpeg_writer = AsyncJpegWriter(maxsize=128)
        self.timelapse = TimelapseScheduler(
            cfg=cfg,
            output_root=self.output,
            cam_timelapse_overrides=self.cam_timelapse_overrides,
            jpeg_writer=self.jpeg_writer,
            rclone_uploader=self.rclone_uploader,
        )

        self.infer_proc: mp.Process | None = None
        self.infer_stop: Any = None
        self.infer_ready = False
        self.infer_last_activity = 0.0
        self.infer_restarts = 0
        self.infer_next_start = 0.0
        self.infer_pending_since: dict[tuple[str, int], float] = {}
        self._gpu_memory_warning_logged = False

        for name in cfg["cameras"]:
            self.frame_queues[name] = ctx.Queue(maxsize=4)
            self.infer_input_queues[name] = ctx.Queue(maxsize=2)
            self.cam_generations[name] = 0
            self.cam_restarts[name] = 0
            self.cam_next_start[name] = 0.0
            self.cam_state[name] = "init"
            self.cam_detail[name] = ""
            self.recorders[name] = CameraRecorder(
                name,
                cfg,
                self.output,
                self.storage,
                self.ledger,
                self.current_session,
                jpeg_writer=self.jpeg_writer,
                rclone_uploader=self.rclone_uploader,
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
        # Per-worker status queue: a force-killed worker can leave a partial
        # message in its queue's pipe. get_nowait() then blocks in _recv
        # waiting for the rest of the message. Never reuse a queue across
        # a worker restart.
        status_q = self.ctx.Queue(maxsize=64)
        proc = self.ctx.Process(
            target=camera_process,
            args=(name, source, self.cfg, self.cam_generations[name], stop_ev,
                  self.frame_queues[name], status_q),
            name=f"cam-{safe_name(name)}",
        )
        proc.start()
        self.cam_procs[name] = proc
        self.cam_stops[name] = stop_ev
        self.status_queues[name] = status_q
        self.cam_state[name] = "starting"
        self.cam_last_packet_at[name] = time.monotonic()
        LOG.info("Started camera worker %s (pid=%s)", name, proc.pid)

    def _stop_camera(self, name: str, reason: str, force: bool = False) -> None:
        proc = self.cam_procs.pop(name, None)
        stop_ev = self.cam_stops.pop(name, None)
        status_q = self.status_queues.pop(name, None)
        if proc is not None:
            terminate_process(proc, stop_ev, grace_sec=2.0, force_immediately=force)
        if status_q is not None:
            close_mp_queue(status_q, timeout_sec=0.5)
        self.recorders[name].close(reason=reason)
        self.cam_state[name] = "stopped"
        self.cam_last_packet_at.pop(name, None)

    def _start_inference(self) -> None:
        det = dict(self.cfg.get("detection", {}))
        det.setdefault("log_level", self.cfg.get("logging", {}).get("level", "INFO"))
        track = self.cfg.get("tracking", {})
        model_path = str(resolve_path(det["model"]))
        device = det.get("device")
        stop_ev = self.ctx.Event()
        # Fresh result_queue per inference generation. The inference
        # process is the only writer; a force-kill mid-put can leave a
        # partial message that makes get_nowait() block in _recv forever.
        result_q = self.ctx.Queue(maxsize=256)
        self.result_queue = result_q
        proc = self.ctx.Process(
            target=inference_process,
            args=(
                model_path,
                device,
                det,
                track,
                self.cam_overrides,
                self.infer_input_queues,
                result_q,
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
        old_result_q = self.result_queue
        self.infer_proc = None
        self.infer_stop = None
        self.result_queue = None
        self.infer_ready = False
        self.infer_pending_since.clear()
        terminate_process(old_proc, old_stop, grace_sec=1.0, force_immediately=True)
        if old_result_q is not None:
            close_mp_queue(old_result_q, timeout_sec=0.5)

    def _drain_queues(self) -> None:
        for _qname, sq in list(self.status_queues.items()):
            while True:
                try:
                    name, gen, state, detail = sq.get_nowait()
                except (queue.Empty, ValueError, OSError):
                    break
                self._handle_status_message(name, gen, state, detail)


        if self.result_queue is not None:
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
                if item[0] == PERFORMANCE_SENTINEL:
                    if isinstance(item[1], str):
                        LOG.debug("%s", item[1])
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
            _t0 = time.monotonic()
            latest: tuple | None = None
            while True:
                try:
                    latest = fq.get_nowait()
                except (queue.Empty, ValueError, OSError):
                    break
            _dt = time.monotonic() - _t0
            if _dt > 0.25:
                LOG.warning(
                    "Frame queue %s drain took %.2fs (type=%s)",
                    name, _dt,
                    type(latest[4]).__name__ if latest and len(latest) > 4 else "none",
                )
            if latest is None:
                continue

            # New format: (name, gen, seq, ts, jpg_bytes, wall_ts, shape)
            # Old format: (name, gen, seq, ts, ndarray, wall_ts) or 5-tuple
            source_jpeg_bytes = 0
            if len(latest) >= 7:
                cam_name, gen, seq, ts, _frame_raw, wall_ts, _shape = latest[:7]
                if isinstance(_frame_raw, (bytes, bytearray)):
                    source_jpeg_bytes = len(_frame_raw)
                    _arr = np.frombuffer(_frame_raw, dtype=np.uint8)
                    frame = cv2.imdecode(_arr, cv2.IMREAD_COLOR)
                    if frame is None:
                        LOG.warning("Camera %s: JPEG decode failed, dropping frame", name)
                        continue
                else:
                    frame = _frame_raw
            elif len(latest) >= 6:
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
                    put_latest(
                        q_in,
                        (
                            name,
                            gen,
                            seq,
                            ts,
                            frame,
                            time.monotonic(),
                            int(frame.nbytes),
                            source_jpeg_bytes,
                        ),
                    )
                    self.infer_pending_since[(name, gen)] = time.monotonic()

    def _handle_status_message(self, name: str, gen: int, state: str, detail: str) -> None:
        prev_gen = self.cam_generations.get(name, 0)
        if gen > prev_gen:
            self.cam_generations[name] = gen
            self.recorders[name].close(reason=f"stream generation {gen}")
            self.infer_pending_since = {
                k: v for k, v in self.infer_pending_since.items() if k[0] != name
            }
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

        # Remove pending entries for cameras that are no longer connected
        active_pending = {
            k: since for k, since in self.infer_pending_since.items()
            if self.cam_state.get(k[0]) == "connected"
        }
        self.infer_pending_since = active_pending

        stale_pending = [k for k, since in self.infer_pending_since.items() if now - since > infer_timeout]
        if stale_pending:
            self._restart_inference(f"no inference output for >{infer_timeout:.0f}s (stalled on {stale_pending[0][0]})")


    def _log_health_summary(self) -> None:
        cam_statuses = []
        for name in self.cfg["cameras"]:
            state = self.cam_state.get(name, "?")
            detail = self.cam_detail.get(name, "")
            status = f"{name}:{state}"
            if detail and state in {"disconnected", "disabled", "failed"}:
                status += f"({detail})"
            restart_count = self.cam_restarts.get(name, 0)
            if restart_count:
                status += f"[restarts={restart_count}]"
            cam_statuses.append(status)
        cams = ", ".join(cam_statuses)
        acct = self.storage.disk_accounting()
        free_gib = acct["disk_free_bytes"] / (1024**3)
        idx_gib = acct["indexed_bytes"] / (1024**3)
        part_gib = acct["partial_bytes"] / (1024**3)
        audio_gib = acct["audio_bytes"] / (1024**3)
        archive_gib = acct["total_archive_bytes"] / (1024**3)
        active_events = sum(1 for r in self.recorders.values() if r.writer is not None)
        infer_status = "ready" if self.infer_ready else "starting"
        if self.infer_proc is not None:
            infer_status += f"(pid={self.infer_proc.pid},restarts={self.infer_restarts})"
        LOG.info(
            "Health: infer=%s cameras=[%s] active_events=%d archive=%.2fGiB disk_free=%.2fGiB",
            infer_status,
            cams,
            active_events,
            archive_gib,
            free_gib,
        )
        if self.storage.enabled and self.storage.max_bytes > 0:
            quota_gib = self.storage.max_bytes / (1024**3)
            quota_percent = 100 * acct["total_archive_bytes"] / self.storage.max_bytes
            LOG.debug(
                "Storage: archive=%.2f/%.2fGiB (%.0f%%; cleanup %d%%->%d%%) "
                "video=%.2f partial=%.2f audio=%.2fGiB disk_free=%.2fGiB (reserve=%.1fGiB)",
                archive_gib,
                quota_gib,
                quota_percent,
                round(self.storage.trigger * 100),
                round(self.storage.target * 100),
                idx_gib,
                part_gib,
                audio_gib,
                free_gib,
                self.storage.min_free / (1024**3),
            )
        else:
            LOG.debug(
                "Storage: archive=%.2fGiB (quota disabled; video=%.2f partial=%.2f "
                "audio=%.2fGiB) disk_free=%.2fGiB (reserve=%.1fGiB)",
                archive_gib,
                idx_gib,
                part_gib,
                audio_gib,
                free_gib,
                self.storage.min_free / (1024**3),
            )

        supervisor_rss = _process_rss_bytes(os.getpid())
        infer_rss = (
            _process_rss_bytes(self.infer_proc.pid)
            if self.infer_proc is not None and self.infer_proc.is_alive()
            else None
        )
        camera_rss = [
            _process_rss_bytes(proc.pid)
            for proc in self.cam_procs.values()
            if proc.is_alive()
        ]
        camera_rss = [value for value in camera_rss if value is not None]
        system_memory = psutil.virtual_memory()
        LOG.debug(
            "Memory: supervisor=%s inference=%s cameras=%s(%d/%d workers) system_available=%s",
            _format_memory_mib(supervisor_rss),
            _format_memory_mib(infer_rss),
            _format_memory_mib(sum(camera_rss)),
            len(camera_rss),
            len(self.cam_procs),
            _format_memory_mib(system_memory.available),
        )

        detection = self.cfg.get("detection", {})
        model = str(detection.get("model", "")).lower()
        backend = str(detection.get("backend", "auto")).lower()
        device = str(detection.get("device", "")).lower()
        if backend == "rtx" or "cuda" in device or model.endswith((".trt", ".engine", ".plan")):
            try:
                gpu_used, gpu_total = _nvidia_memory_usage()
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                if not self._gpu_memory_warning_logged:
                    LOG.warning("Could not read NVIDIA GPU memory via nvidia-smi: %s", exc)
                    self._gpu_memory_warning_logged = True
                LOG.debug("GPU memory: unavailable")
            else:
                LOG.debug(
                    "GPU memory: used=%s total=%s",
                    _format_memory_mib(gpu_used),
                    _format_memory_mib(gpu_total),
                )

    def run(self) -> int:
        interval = float(self.cfg.get("health", {}).get("interval_seconds", 300))
        cleanup_thread = threading.Thread(target=self.storage.run, args=(self.stop_event,), daemon=True)
        cleanup_thread.start()
        self.jpeg_writer.start()
        self.notifier.start()
        self.meshcore_notifier.start()
        last_summary = 0.0

        for name in self.cfg["cameras"]:
            self._start_camera(name)
        self._start_inference()

        try:
            while not self.stop_event.is_set():
                self._drain_queues()
                sd_notify("WATCHDOG=1")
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
        self.jpeg_writer.stop()
        self.rclone_uploader.close()
        self.storage.cleanup_once()
        self.storage.close()

        for q in (
            *self.frame_queues.values(),
            *self.infer_input_queues.values(),
            *self.status_queues.values(),
            self.result_queue,
        ):
            if q is not None:
                close_mp_queue(q, timeout_sec=0.5)
        self.status_queues.clear()
        LOG.info("Bipod Live stopped cleanly")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Bipod Live v{VERSION}")
    parser.add_argument("-c", "--config", default="config.yaml", help="Path to YAML configuration file")
    parser.add_argument("--log-level", default=None, help="Override logging level")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    faulthandler.enable(all_threads=True)
    # Periodic all-thread stack dump to stderr (journald) so a hang
    # leaves a traceback even without py-spy attached.
    faulthandler.dump_traceback_later(3000, repeat=True)
    args = parse_args(argv)
    cfg_path = resolve_path(args.config)
    cfg = load_config(cfg_path)
    tz_applied = apply_timezone(cfg.get("timezone"))
    validate_config(cfg)

    log_cfg = cfg.get("logging", {})
    level_name = str(args.log_level or log_cfg.get("level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)
    log_cfg["level"] = level_name
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    from logging.handlers import RotatingFileHandler

    log_path = resolve_log_path(cfg)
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
    LOG.info("Writing logs to %s", log_path)

    ctx = mp.get_context("spawn")
    supervisor = Supervisor(cfg, ctx)

    def _handle_signal(signum, _frame) -> None:
        LOG.info("Received signal %s; requesting shutdown", signum)
        supervisor.stop_event.set()
        threading.Timer(4.0, lambda: os._exit(1)).start()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    return supervisor.run()


if __name__ == "__main__":
    raise SystemExit(main())
