#!/usr/bin/env python3
"""Bipod Live v4.24 - supervised multi-camera event recorder (unified backends).

Architecture:
  * One restartable capture process per camera (RTSP/HTTP/OpenCV reconnection,
    optional junk-frame prefilter before IPC).
  * One supervised inference process sharing a single backend detector
    (`ov`, `rtx`, `rknn`, or `auto`) across all cameras.
  * Main process owns event recording, pre-event buffers, SQLite archive,
    per-camera timelapse scheduling, stationary vehicle gating, and cleanup.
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
        for list_key in ("classes", "exclude", "exclude_classes"):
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
    for list_key in ("classes", "exclude", "exclude_classes"):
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

    forensics_cfg = cfg.get("forensics", {})
    if forensics_cfg is not None and not isinstance(forensics_cfg, dict):
        raise ValueError("'forensics' must be a YAML mapping")
    if isinstance(forensics_cfg, dict) and "watermark_transparency" in forensics_cfg:
        tr = float(forensics_cfg["watermark_transparency"])
        if not 0.0 <= tr <= 1.0:
            raise ValueError("forensics.watermark_transparency must be between 0.0 and 1.0")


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
                if frozen_timeout > 0 or junk_enabled:
                    small_64 = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA)

                if frozen_timeout > 0 and small_64 is not None:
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
                    put_latest(output, (name, generation, sequence, now, frame))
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


def _prepare_inference_batches(
    frame: np.ndarray,
    frame_mode: str,
    imgsz: int,
    tile_size: int,
    tile_overlap: int,
    auto_max: int = 0,
) -> list[tuple[int, int, float, float, np.ndarray]]:
    """Return `(ox, oy, scale_x, scale_y, img_bgr)` batches for `detector.predict_bgr`."""
    orig_h, orig_w = frame.shape[:2]
    mode = _normalize_frame_mode(frame_mode, "auto")
    target_sz = _resolve_target_infer_size(imgsz, tile_size)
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
        out_batches: list[tuple[int, int, float, float, np.ndarray]] = []
        for ox, oy, tile in make_tiles(work_frame, t_size, t_overlap):
            th, tw = tile.shape[:2]
            if th != target_sz or tw != target_sz:
                interp = cv2.INTER_AREA if (target_sz < tw or target_sz < th) else cv2.INTER_LINEAR
                tile_resized = cv2.resize(tile, (target_sz, target_sz), interpolation=interp)
                tsx = (float(tw) / float(target_sz)) * cap_scale_x
                tsy = (float(th) / float(target_sz)) * cap_scale_y
                out_batches.append((ox, oy, tsx, tsy, tile_resized))
            else:
                out_batches.append((ox, oy, cap_scale_x, cap_scale_y, tile))
        return out_batches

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
        if dist >= (max(1, int(frame_width)) * self.min_move_ratio):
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

    g_allow = _normalize_class_tokens(global_allow)
    c_allow = _normalize_class_tokens(cam_allow)
    g_excl = _normalize_class_tokens(global_exclude)
    c_excl = _normalize_class_tokens(cam_exclude)

    keep_flags: list[bool] = []
    for cid in det.class_id:
        cid_tok = str(int(cid)).strip().lower()
        name_tok = str(id_to_name.get(int(cid), "")).strip().lower()
        tokens = {t for t in (cid_tok, name_tok) if t}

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


_FORENSICS_MOD: Any = None
_FORENSICS_LOAD_ATTEMPTED = False
_FORENSICS_WARNED = False


def _load_forensics_module(cfg: dict[str, Any] | None = None) -> Any:
    """Lazily load bipod_forensic.py or forensics.py without impacting startup or inference."""
    global _FORENSICS_MOD, _FORENSICS_LOAD_ATTEMPTED, _FORENSICS_WARNED
    if _FORENSICS_MOD is not None:
        return _FORENSICS_MOD
    if _FORENSICS_LOAD_ATTEMPTED:
        return None
    _FORENSICS_LOAD_ATTEMPTED = True

    fcfg = (cfg or {}).get("forensics", {}) if isinstance(cfg, dict) else {}
    custom_path = fcfg.get("module_path") if isinstance(fcfg, dict) else None
    candidates: list[Path] = []
    if custom_path:
        candidates.append(resolve_path(custom_path))
    candidates.extend([
        SCRIPT_DIR / "bipod_forensic.py",
        SCRIPT_DIR / "forensics.py",
        SCRIPT_DIR.parent / "bipod_forensic.py",
        SCRIPT_DIR.parent / "forensics.py",
        Path.cwd() / "bipod_forensic.py",
        Path.cwd() / "forensics.py",
    ])

    for cand in candidates:
        if cand.is_file():
            try:
                import importlib.util

                spec = importlib.util.spec_from_file_location("bipod_forensics_runtime", str(cand))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    # Register BEFORE exec_module so @dataclass can resolve
                    # sys.modules[cls.__module__] during class creation.
                    sys.modules.setdefault("bipod_forensics_runtime", mod)
                    spec.loader.exec_module(mod)
                    _FORENSICS_MOD = mod
                    LOG.info("Loaded forensics module from %s", cand)
                    return _FORENSICS_MOD
            except Exception as exc:
                if not _FORENSICS_WARNED:
                    LOG.warning("Failed loading forensics module from %s: %s", cand, exc)
                    _FORENSICS_WARNED = True

    for mod_name in ("bipod_forensic", "forensics"):
        try:
            mod = __import__(mod_name)
            _FORENSICS_MOD = mod
            LOG.info("Loaded forensics module %s from PYTHONPATH", mod_name)
            return _FORENSICS_MOD
        except ImportError:
            continue

    if not _FORENSICS_WARNED:
        LOG.warning("No forensics module found (bipod_forensic.py / forensics.py); forensic features disabled")
        _FORENSICS_WARNED = True
    return None


def _build_forensic_config(cfg: dict[str, Any], fmod: Any) -> Any:
    fcfg = cfg.get("forensics", {}) if isinstance(cfg.get("forensics"), dict) else {}
    if not hasattr(fmod, "ForensicConfig"):
        return None
    if hasattr(fmod.ForensicConfig, "from_dict"):
        obj = fmod.ForensicConfig.from_dict(cfg)
        if "jpeg_quality" not in fcfg and isinstance(cfg.get("timelapse"), dict):
            tl_q = cfg["timelapse"].get("jpeg_quality")
            if tl_q is not None and hasattr(obj, "jpeg_quality"):
                obj.jpeg_quality = max(50, min(100, int(tl_q)))
        if hasattr(obj, "origin") and not obj.origin:
            obj.origin = _build_origin_for_camera(cfg, fmod, "")
        return obj
    return fmod.ForensicConfig(
        watermark_enabled=bool(fcfg.get("watermark_enabled", True)),
        watermark_position=str(fcfg.get("watermark_position", "bottom_left")),
        watermark_compact=str(fcfg.get("watermark_compact", "auto")),
        jpeg_metadata_enabled=bool(fcfg.get("jpeg_metadata_enabled", True)),
        sha256_snapshot_enabled=bool(fcfg.get("sha256_snapshot_enabled", True)),
        sha256_source_enabled=bool(fcfg.get("sha256_source_enabled", False)),
        watermark_transparency=float(fcfg.get("watermark_transparency", 0.85)),
        watermark_bg_dark=bool(fcfg.get("watermark_bg_dark", True)),
        watermark_font_weight=int(fcfg.get("watermark_font_weight", 400)),
        watermark_font_size_scale=float(fcfg.get("watermark_font_size_scale", 0.001)),
    )


def _build_origin_for_camera(cfg: dict[str, Any], fmod: Any, cam_name: str) -> dict[str, Any]:
    fcfg = cfg.get("forensics", {}) if isinstance(cfg.get("forensics"), dict) else {}
    origin_cfg = fcfg.get("origin", {}) if isinstance(fcfg.get("origin"), dict) else {}
    tz_str = str(cfg.get("timezone") or os.environ.get("TZ", DEFAULT_TZ_POSIX))
    if hasattr(fmod, "build_origin_metadata"):
        return fmod.build_origin_metadata(
            site=str(origin_cfg.get("site", "")),
            operator=str(origin_cfg.get("operator", "")),
            location=str(origin_cfg.get("location", "")),
            camera=cam_name,
            device_id=origin_cfg.get("device_id"),
            timezone_name=tz_str,
            extra=origin_cfg.get("extra") if isinstance(origin_cfg.get("extra"), dict) else None,
        )
    origin = {
        "site": str(origin_cfg.get("site", "")),
        "operator": str(origin_cfg.get("operator", "")),
        "location": str(origin_cfg.get("location", "")),
        "camera": cam_name,
        "timezone": tz_str,
    }
    if origin_cfg.get("device_id") is not None:
        origin["device_id"] = origin_cfg.get("device_id")
    if isinstance(origin_cfg.get("extra"), dict):
        origin["extra"] = origin_cfg["extra"]
    return origin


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
        last_heartbeat = time.monotonic()
        rr_names = list(input_queues.keys())
        rr_idx = 0

        # Lightweight per-camera inference profiling. Set
        # detection.performance_log_interval_sec: 0 to disable.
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

            name, generation, sequence, timestamp, frame = packet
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
            if hasattr(detector, "input_size") and int(getattr(detector, "input_size", 0) or 0) != effective_target_sz:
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
            id_to_name: dict[int, str] = {}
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
                        id_to_name[int(cid_val)] = str(cname_val)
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

            if len(tracked):
                tracker_ids = getattr(tracked, "tracker_id", None)
                confs = getattr(tracked, "confidence", None)
                now_ts = time.monotonic()
                frame_w = frame.shape[1]

                for idx in range(len(tracked)):
                    c_id = int(tracked.class_id[idx])
                    class_name = id_to_name.get(c_id, str(c_id))
                    conf_val = float(confs[idx]) if confs is not None and idx < len(confs) else 0.0
                    if conf_val > max_confidence:
                        max_confidence = conf_val

                    raw_tid = tracker_ids[idx] if tracker_ids is not None else None
                    tid = int(raw_tid) if raw_tid is not None and int(raw_tid) >= 0 else -1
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

            track_details: list[tuple[int, str, float, list[float], bool]] = []
            if len(tracked):
                tracker_ids = getattr(tracked, "tracker_id", None)
                confs = getattr(tracked, "confidence", None)
                now_ts = time.monotonic()
                frame_w = frame.shape[1]
                for idx in range(len(tracked)):
                    c_id = int(tracked.class_id[idx])
                    class_name = id_to_name.get(c_id, str(c_id))
                    conf_val = float(confs[idx]) if confs is not None and idx < len(confs) else 0.0
                    raw_tid = tracker_ids[idx] if tracker_ids is not None else None
                    tid = int(raw_tid) if raw_tid is not None and int(raw_tid) >= 0 else -1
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
                    box_list = [float(v) for v in tracked.xyxy[idx]]
                    track_details.append((tid, class_name, conf_val, box_list, should_fire))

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
        try:
            for p in self.output.glob("**/*.partial.mp4"):
                try:
                    partial_bytes += p.stat().st_size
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
                        sidecar = Path(f"{ev_path}.forensic.json")
                        ev_path.unlink(missing_ok=True)
                        sidecar.unlink(missing_ok=True)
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
    """Per-camera ring buffer and isolated event writer."""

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
            free_bytes = shutil.disk_usage(self.output).free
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
            writer = cv2.VideoWriter(
                str(self.tmp),
                cv2.VideoWriter_fourcc(*str(self.rec.get("fourcc", "mp4v"))),
                max(1.0, float(self.rec.get("fps", 15))),
                (w, h),
            )
        except Exception as exc:
            self.error_count += 1
            self.last_error = str(exc)
            self.tmp = self.final = self.event_id = None
            LOG.exception("VideoWriter threw exception for camera %s", self.name)
            return

        if not writer.isOpened():
            writer.release()
            if self.tmp:
                self.tmp.unlink(missing_ok=True)
            self.tmp = self.final = self.event_id = None
            self.error_count += 1
            self.last_error = "VideoWriter failed to open"
            LOG.error("VideoWriter could not open for camera %s", self.name)
            return

        self.writer = writer
        self.event_start = packet.timestamp
        self.event_start_iso = now_iso()
        self.last_written = -1.0
        self.peak_confidence = 0.0
        self.primary_track_id = 0

        for old in list(self.buffer):
            if (
                old.generation == packet.generation
                and old.timestamp <= packet.timestamp
                and packet.timestamp - old.timestamp <= self.pre_seconds + 0.5
            ):
                try:
                    self.writer.write(old.frame)
                    self.last_written = old.timestamp
                except Exception as exc:
                    self.error_count += 1
                    self.last_error = str(exc)
                    LOG.exception("Prebuffer write failed for %s", self.name)
                    self._close("prebuffer_write_error")
                    return


    def _update_best_track_candidates(
        self,
        generation: int,
        sequence: int,
        result_time: float,
        track_details: list[tuple[int, str, float, list[float], bool]],
    ) -> None:
        fcfg = self.cfg.get("forensics", {}) if isinstance(self.cfg, dict) else {}
        if not bool(fcfg.get("enabled", True)) or not bool(fcfg.get("snapshots_enabled", True)):
            return
        if not bool(fcfg.get("best_track_snapshots_enabled", False)):
            return
        min_conf = float(fcfg.get("best_track_min_confidence", 0.0) or 0.0)
        pkt = None
        for item in reversed(self.buffer):
            if item.generation == generation and item.sequence == sequence:
                pkt = item
                break
        if pkt is None or pkt.frame is None or pkt.frame.size == 0:
            return

        for tid, class_name, conf_val, xyxy, should_fire in track_details:
            if tid < 0 or not should_fire:
                continue
            if conf_val < min_conf:
                continue
            existing = self._best_track_candidates.get(tid)
            if existing is None or conf_val > existing["confidence"]:
                self._best_track_candidates[tid] = {
                    "track_id": int(tid),
                    "class_name": str(class_name),
                    "confidence": float(conf_val),
                    "xyxy": list(xyxy),
                    "frame": pkt.frame.copy(),
                    "timestamp": float(pkt.timestamp),
                    "offset_sec": max(0.0, float(pkt.timestamp - self.event_start)),
                }

    def _export_best_track_snapshots(
        self,
        event_id: str,
        target_final: Path,
        started_iso: str,
        ended_iso: str,
        duration_sec: float,
    ) -> None:
        if not self._best_track_candidates:
            return
        fcfg = self.cfg.get("forensics", {}) if isinstance(self.cfg, dict) else {}
        if not bool(fcfg.get("enabled", True)) or not bool(fcfg.get("snapshots_enabled", True)):
            return
        if not bool(fcfg.get("best_track_snapshots_enabled", False)):
            return
        fmod = _load_forensics_module(self.cfg)
        if fmod is None or not hasattr(fmod, "export_forensic_snapshot"):
            return

        mode = str(fcfg.get("best_track_snapshot_mode", "crop")).strip().lower()
        padding = max(0.0, float(fcfg.get("best_track_crop_padding", 0.15) or 0.0))
        f_cfg_obj = _build_forensic_config(self.cfg, fmod)
        det_cfg = self.cfg.get("detection", {}) if isinstance(self.cfg.get("detection"), dict) else {}
        model_path_str = str(det_cfg.get("model", "unknown"))
        backend_str = str(det_cfg.get("backend", "unknown"))
        tile_sz = int(det_cfg.get("tile_size", 640) or 640)
        max_edge = int(det_cfg.get("auto_max", 1920) or 1920)

        proc_ctx = (
            fmod.collect_processor_context(
                backend_name=backend_str,
                model_path=model_path_str,
                device=str(det_cfg.get("device") or "AUTO"),
                tile_size=tile_sz,
                max_edge=max_edge,
                mode=str(det_cfg.get("frame_mode") or "auto"),
            )
            if hasattr(fmod, "collect_processor_context")
            else {}
        )
        video_prov = (
            fmod.VideoProvenance(
                source_filename=target_final.name,
                source_relpath=str(target_final),
                container_format=target_final.suffix.lstrip(".").lower() or "mp4",
                duration_sec=duration_sec,
            )
            if hasattr(fmod, "VideoProvenance")
            else None
        )

        snap_dir = target_final.parent / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)

        for tid, cand in sorted(self._best_track_candidates.items()):
            full_frame = cand["frame"]
            if full_frame is None or full_frame.size == 0:
                continue
            xyxy = cand["xyxy"]
            if mode == "full_frame" or not hasattr(fmod, "crop_from_full_frame"):
                img_to_save = full_frame
                subj_box = (
                    int(round(xyxy[0])),
                    int(round(xyxy[1])),
                    int(round(xyxy[2])),
                    int(round(xyxy[3])),
                )
            else:
                img_to_save, subj_box = fmod.crop_from_full_frame(
                    full_frame,
                    xyxy,
                    padding=padding,
                    min_size=16,
                    fallback_full_frame=True,
                )

            conf_tag = f"{cand['confidence']:.4f}".replace(".", "p")
            safe_cls = _sanitise_label(cand["class_name"])
            fname = f"{target_final.stem}_t{tid}_{safe_cls}_conf{conf_tag}.jpg"

            if hasattr(fmod, "build_snapshot_provenance") and video_prov is not None:
                prov = fmod.build_snapshot_provenance(
                    event_id=event_id,
                    video_prov=video_prov,
                    processor_ctx=proc_ctx,
                    detection_class=cand["class_name"],
                    track_id=tid,
                    confidence=cand["confidence"],
                    detection_timestamp_sec=cand["offset_sec"],
                    snapshot_shape=img_to_save.shape,
                )
            else:
                prov = {
                    "event_id": event_id,
                    "source_filename": target_final.name,
                    "detection_class": cand["class_name"],
                    "track_id": tid,
                    "confidence": round(float(cand["confidence"]), 4),
                    "detection_timestamp_sec": round(float(cand["offset_sec"]), 2),
                }

            ok_s, sha_s, _ = fmod.export_forensic_snapshot(
                snapshot_dir=str(snap_dir),
                filename=fname,
                crop_bgr=img_to_save,
                provenance=prov,
                config=f_cfg_obj,
                subject_box_in_crop=subj_box,
                logger=LOG.warning,
            )
            if ok_s:
                LOG.info(
                    "Saved best track snapshot event=%s track=%d class=%s conf=%.4f file=%s sha256=%s",
                    event_id,
                    tid,
                    cand["class_name"],
                    cand["confidence"],
                    fname,
                    (sha_s or "")[:12],
                )

    def _close(self, reason: str) -> None:
        if self.writer is None:
            return
        writer, self.writer = self.writer, None
        tmp, final, event_id = self.tmp, self.final, self.event_id
        event_start, event_start_iso = self.event_start, self.event_start_iso
        peak_conf, primary_tid = self.peak_confidence, self.primary_track_id
        last_written = self.last_written
        session = self.session_provider()
        final_classes = set(self.active_classes) | self.ledger.get_recording_classes(self.name, session)
        final_label = build_event_label(final_classes)
        objects_csv = ",".join(sorted(final_classes))
        end_mono = last_written if last_written >= event_start else time.monotonic()
        duration_sec = round(max(0.0, end_mono - event_start), 2)
        ended_iso = now_iso()

        try:
            writer.release()
            if tmp and tmp.exists():
                size = tmp.stat().st_size
                if size >= 4096:
                    target_final = final
                    if event_id and self.event_stamp and self.event_day:
                        try:
                            _desired_tmp, desired_final = _build_event_paths(
                                self.output,
                                self.name,
                                event_id,
                                final_label,
                                self.event_stamp,
                                self.event_day,
                                folder_order=self.folder_order,
                            )
                            if desired_final != final:
                                target_final = desired_final
                        except OSError:
                            LOG.exception("Could not compute final event path for %s", self.name)

                    if target_final is not None:
                        os.replace(tmp, target_final)
                        try:
                            self._export_best_track_snapshots(
                                event_id=event_id or target_final.stem,
                                target_final=target_final,
                                started_iso=event_start_iso,
                                ended_iso=ended_iso,
                                duration_sec=duration_sec,
                            )
                        except Exception:
                            LOG.exception("Best-track snapshot export failed for %s", target_final.name)
                        forensic_sha = None
                        fcfg = self.cfg.get("forensics", {}) if isinstance(self.cfg.get("forensics"), dict) else {}
                        if bool(fcfg.get("enabled", True)) and bool(fcfg.get("videos_enabled", True)):
                            fmod = _load_forensics_module(self.cfg)
                            if fmod is not None and hasattr(fmod, "process_video_with_forensics"):
                                try:
                                    f_cfg_obj = _build_forensic_config(self.cfg, fmod)
                                    secret_env = str(
                                        getattr(f_cfg_obj, "hmac_key_env", None)
                                        or fcfg.get("hmac_key_env", "BIPOD_FORENSIC_HMAC_KEY")
                                    )
                                    explicit_key = getattr(f_cfg_obj, "hmac_key", None) or fcfg.get("hmac_key")
                                    signing_secret = (
                                        fmod.resolve_signing_secret(explicit_key, env_var=secret_env)
                                        if hasattr(fmod, "resolve_signing_secret")
                                        else explicit_key
                                    )
                                    v_res = fmod.process_video_with_forensics(
                                        video_path=str(target_final),
                                        output_video_path=str(target_final),
                                        watermark_enabled=bool(fcfg.get("watermark_enabled", True)),
                                        watermark_position=str(fcfg.get("watermark_position", "bottom_left")),
                                        watermark_compact=str(fcfg.get("watermark_compact", "auto")),
                                        watermark_transparency=float(fcfg.get("watermark_transparency", 0.85)),
                                        primary_class=final_label,
                                        track_id=int(primary_tid),
                                        confidence=float(peak_conf),
                                        event_id=event_id,
                                        origin=_build_origin_for_camera(self.cfg, fmod, self.name),
                                        embed_container_tags=bool(fcfg.get("embed_container_metadata", True)),
                                        write_sidecar=bool(fcfg.get("write_sidecar", True)),
                                        signing_secret=signing_secret,
                                        sample_frame_hashes=bool(fcfg.get("sample_frame_hashes", True)),
                                        started_iso=event_start_iso,
                                        ended_iso=ended_iso,
                                        duration_sec=duration_sec,
                                        config=f_cfg_obj,
                                    )
                                    if v_res and v_res.get("ok"):
                                        forensic_sha = v_res.get("artifact_sha256")
                                    else:
                                        LOG.warning("Video forensic skipped/failed for %s: %s", target_final.name, v_res)
                                except Exception:
                                    LOG.exception("Video forensic hook failed for %s", target_final)
                        elif bool(fcfg.get("enabled", True)) and bool(fcfg.get("hash_videos_only", False)):
                            fmod = _load_forensics_module(self.cfg)
                            if fmod is not None and hasattr(fmod, "compute_sha256_file"):
                                forensic_sha = fmod.compute_sha256_file(str(target_final))

                        reg_objects = objects_csv
                        if forensic_sha:
                            reg_objects = (
                                f"{objects_csv} | sha256={forensic_sha}" if objects_csv else f"sha256={forensic_sha}"
                            )

                        self.storage.register(
                            {
                                "id": event_id,
                                "camera": self.name,
                                "path": str(target_final),
                                "started": event_start_iso,
                                "ended": ended_iso,
                                "duration": duration_sec,
                                "objects": reg_objects,
                                "label": final_label,
                            }
                        )
                        LOG.info(
                            "Finalized event camera=%s id=%s label=%s path=%s reason=%s size=%d",
                            self.name,
                            event_id,
                            final_label,
                            target_final.name,
                            reason,
                            size,
                        )
                elif size > 0:
                    LOG.warning("Preserving tiny partial recording (%d bytes) for %s: %s", size, self.name, tmp.name)
                else:
                    tmp.unlink(missing_ok=True)
        except Exception as exc:
            self.error_count += 1
            self.last_error = str(exc)
            LOG.exception("Could not finalize event for %s (partial preserved if present)", self.name)
        finally:
            self.tmp = self.final = self.event_id = None
            self.event_stamp = self.event_day = ""
            self.last_written = -1.0
            self.peak_confidence = 0.0
            self.primary_track_id = 0
            self._best_track_candidates.clear()
            self.active_classes.clear()
            self.ledger.clear_recording_classes(self.name, session)

    def consume(self, packet: FramePacket) -> None:
        """Process a frame safely; recording errors are isolated to this camera."""
        try:
            self.last_frame_at = packet.timestamp
            self.buffer.append(packet)
            self.buffer_bytes += int(packet.frame.nbytes)
            cutoff = packet.timestamp - self.pre_seconds
            while self.buffer and (
                self.buffer[0].timestamp < cutoff
                or (self.prebuffer_max_bytes > 0 and self.buffer_bytes > self.prebuffer_max_bytes)
            ):
                removed = self.buffer.popleft()
                self.buffer_bytes = max(0, self.buffer_bytes - int(removed.frame.nbytes))

            now = time.monotonic()
            if self.writer is not None and now - self.last_disk_check >= 5.0:
                self.last_disk_check = now
                try:
                    free_bytes = shutil.disk_usage(self.output).free
                    if free_bytes < self.storage.min_free:
                        LOG.critical(
                            "Stopping active event for %s: free space %.2f GiB (%d B) fell below reserve %.2f GiB (%d B)",
                            self.name,
                            free_bytes / (1024**3),
                            free_bytes,
                            self.storage.min_free / (1024**3),
                            self.storage.min_free,
                        )
                        self._close("disk_reserve_reached")
                except OSError:
                    LOG.exception("Could not check disk space for %s", self.name)

            active = bool(self.last_activity and now <= self.last_activity + self.grace)
            if active and self.writer is None:
                self._start(packet)

            if self.writer is not None:
                if self.max_event and packet.timestamp - self.event_start >= self.max_event:
                    self._close("maximum_duration")
                    if active:
                        self._start(packet)
                if self.writer is not None and packet.timestamp > self.last_written:
                    try:
                        self.writer.write(packet.frame)
                        self.last_written = packet.timestamp
                    except Exception as exc:
                        self.error_count += 1
                        self.last_error = str(exc)
                        LOG.exception("Video write failed for %s", self.name)
                        self._close("write_error")
                if self.writer is not None and not self.writer.isOpened():
                    self.error_count += 1
                    self.last_error = "VideoWriter became unavailable"
                    LOG.error("Video writer became unavailable for %s", self.name)
                    self._close("writer_unavailable")
                if not active:
                    self._close("event_timeout")
        except Exception as exc:
            self.error_count += 1
            self.last_error = str(exc)
            LOG.exception("Isolated recorder error on camera %s", self.name)
            self._close("recorder_exception")

    def disconnect(self, reason: str) -> None:
        self._close(reason)
        self.buffer.clear()
        self.buffer_bytes = 0
        self.last_activity = 0.0
        self.active_classes.clear()
        self.peak_confidence = 0.0
        self.primary_track_id = 0
        self._best_track_candidates.clear()

    def close(self) -> None:
        self._close("shutdown")
        self.buffer.clear()
        self.buffer_bytes = 0
        self._best_track_candidates.clear()


class TimelapseScheduler:
    """Per-camera full-resolution JPEG timelapse writer on a single thread."""

    def __init__(
        self,
        cfg: dict[str, Any],
        output: Path,
        frame_provider: Callable[[str], FramePacket | None],
        stop_event: threading.Event,
    ) -> None:
        self.cfg = cfg if isinstance(cfg, dict) else {}
        tl_cfg = self.cfg.get("timelapse", {})
        self.enabled = bool(tl_cfg.get("enabled", False))
        self.global_interval = max(2.0, float(tl_cfg.get("interval_seconds", 60.0)))
        self.output_dir = output / TIMELAPSE_ROOT_NAME
        self.jpeg_quality = tl_cfg.get("jpeg_quality")
        if self.jpeg_quality is not None:
            self.jpeg_quality = max(1, min(100, int(self.jpeg_quality)))
        self.min_free_disk_gb = max(0.0, float(tl_cfg.get("min_free_disk_gb", 5.0)))

        self.frame_provider = frame_provider
        self.stop_event = stop_event
        self.intervals: dict[str, float] = {}
        self.next_due: dict[str, float] = {}
        self.last_sequence: dict[str, int] = {}
        self.last_skip_log: dict[str, float] = {}
        self._thread: threading.Thread | None = None

    def configure_camera(self, name: str, override: dict[str, Any] | None) -> None:
        if not self.enabled:
            return
        override = override if isinstance(override, dict) else {}
        interval = max(2.0, float(override.get("interval_seconds", self.global_interval)))
        self.intervals[name] = interval
        self.next_due[name] = time.monotonic() + interval
        self.last_sequence[name] = -1
        LOG.info("Timelapse enabled for %s every %.1fs", name, interval)

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="timelapse-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            now = time.monotonic()
            for cam_name in list(self.next_due.keys()):
                if now >= self.next_due[cam_name]:
                    self._save_frame(cam_name, now)
                    self.next_due[cam_name] = now + self.intervals[cam_name]

            next_wake = min(
                (max(0.05, d - now) for d in self.next_due.values()),
                default=1.0,
            )
            self.stop_event.wait(min(1.0, next_wake))

    def _save_frame(self, cam_name: str, now: float) -> None:
        packet = self.frame_provider(cam_name)
        if packet is None or packet.frame is None:
            self._rate_limited_log(cam_name, "no frame available", now)
            return

        if packet.sequence == self.last_sequence.get(cam_name, -1):
            self._rate_limited_log(cam_name, "no new frame since last save", now)
            return

        if self.min_free_disk_gb > 0:
            try:
                free_gb = shutil.disk_usage(self.output_dir.parent).free / (1024**3)
                if free_gb < self.min_free_disk_gb:
                    self._rate_limited_log(
                        cam_name,
                        f"disk below {self.min_free_disk_gb}GB free ({free_gb:.1f}GB available)",
                        now,
                    )
                    return
            except OSError:
                self._rate_limited_log(cam_name, "disk usage check failed", now)
                return

        now_local = datetime.now()
        day_folder = now_local.strftime("%Y-%m-%d")
        target_dir = self.output_dir / safe_name(cam_name) / day_folder
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            LOG.exception("Could not create timelapse directory %s", target_dir)
            return

        stamp = now_local.strftime("%Y%m%d_%H%M%S")
        base_stem = f"{safe_name(cam_name)}_{stamp}"
        target = target_dir / f"{base_stem}.jpg"
        counter = 1
        while target.exists():
            target = target_dir / f"{base_stem}_{counter:03d}.jpg"
            counter += 1

        import hashlib

        fcfg = self.cfg.get("forensics", {}) if isinstance(self.cfg, dict) else {}
        fmod = (
            _load_forensics_module(self.cfg)
            if bool(fcfg.get("enabled", True)) and bool(fcfg.get("snapshots_enabled", True))
            else None
        )
        if fmod is not None and hasattr(fmod, "process_snapshot_with_forensics"):
            try:
                det_cfg = self.cfg.get("detection", {}) if isinstance(self.cfg.get("detection"), dict) else {}
                f_cfg_obj = _build_forensic_config(self.cfg, fmod)
                origin_info = _build_origin_for_camera(self.cfg, fmod, cam_name)
                snap_event_id = f"tl_{safe_name(cam_name)}_{stamp}_{packet.sequence}"
                ok_snap, msg_or_hash, snap_hash = fmod.process_snapshot_with_forensics(
                    image=packet.frame,
                    snapshot_dir=str(target_dir),
                    video_rel=f"{safe_name(cam_name)}/{day_folder}",
                    video_path=str(packet.sequence),
                    primary_class="timelapse",
                    track_id=int(packet.sequence),
                    confidence=1.0,
                    timestamp=float(packet.timestamp),
                    event_id=snap_event_id,
                    config=f_cfg_obj,
                    backend=str(det_cfg.get("backend", "")),
                    model=str(det_cfg.get("model", "")),
                    precision=str(origin_info.get("timezone", "")),
                    model_input_size=(int(det_cfg.get("imgsz", 640)), int(det_cfg.get("imgsz", 640))),
                )

                if ok_snap:
                    # The forensic helper returns:
                    # (success, final_path, sha256)
                    forensic_path = Path(str(msg_or_hash))

                    if forensic_path.is_file():
                        disk_sha = hashlib.sha256(
                            forensic_path.read_bytes()
                        ).hexdigest()

                        reported_sha = str(snap_hash or "").lower()

                        if (
                            reported_sha
                            and len(reported_sha) == 64
                            and reported_sha != disk_sha
                        ):
                            LOG.error(
                                "Forensic timelapse SHA256 mismatch for %s: "
                                "reported=%s disk=%s",
                                forensic_path,
                                reported_sha,
                                disk_sha,
                            )
                            return

                        self.last_sequence[cam_name] = packet.sequence

                        LOG.info(
                            "Forensic timelapse saved: %s "
                            "(camera=%s sequence=%s sha256=%s)",
                            forensic_path,
                            cam_name,
                            packet.sequence,
                            disk_sha,
                        )
                        return

                    LOG.error(
                        "Forensic timelapse reported success but file "
                        "does not exist: camera=%s returned_path=%s",
                        cam_name,
                        msg_or_hash,
                    )
                    # Do not mark this sequence as saved.
                    # Continue into direct JPEG fallback below.

                else:
                    LOG.warning(
                        "Forensic timelapse fell back to raw JPEG for %s: %s",
                        cam_name,
                        msg_or_hash,
                    )

            except Exception:
                LOG.exception("Forensic timelapse hook failed for %s; falling back to direct JPEG", cam_name)

        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality] if self.jpeg_quality is not None else []
        try:
            ok, buf = cv2.imencode(".jpg", packet.frame, encode_params)
        except Exception:
            LOG.exception("JPEG encode failed for %s", cam_name)
            return
        if not ok:
            LOG.warning("JPEG encode returned False for %s", cam_name)
            return

        jpg_bytes = buf.tobytes()
        expected_sha = hashlib.sha256(jpg_bytes).hexdigest()
        tmp = target.with_suffix(".jpg.tmp")
        try:
            with tmp.open("wb") as fh:
                fh.write(jpg_bytes)
            os.replace(tmp, target)
            disk_sha = hashlib.sha256(target.read_bytes()).hexdigest()
            if disk_sha != expected_sha:
                LOG.error("Timelapse SHA256 verification failed for %s: expected=%s disk=%s", target, expected_sha, disk_sha)
                return
        except OSError:
            LOG.exception("Could not write timelapse file %s", target)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return

        self.last_sequence[cam_name] = packet.sequence
        LOG.debug("Timelapse saved: %s (sha256=%s)", target, disk_sha)

    def _rate_limited_log(self, cam_name: str, reason: str, now: float) -> None:
        last = self.last_skip_log.get(cam_name, 0.0)
        if now - last >= 60.0:
            LOG.warning("Timelapse skipped for %s: %s", cam_name, reason)
            self.last_skip_log[cam_name] = now


class Supervisor:
    def __init__(self, cfg: dict[str, Any], model_path: Path, output: Path):
        self.cfg = cfg
        self.output = output
        self.ctx = mp.get_context("spawn")
        self.stop = self.ctx.Event()
        self.thread_stop = threading.Event()
        self.status_queues: dict[str, Any] = {}
        self.inference_inputs: dict[str, Any] = {}
        self.inference_output: Any = None
        self.model_path = str(model_path)
        self.model_cfg = cfg.get("detection", {})
        self.track_cfg = {
            "activation_threshold": 0.5,
            "minimum_consecutive_frames": 2,
            "minimum_iou_threshold": 0.1,
            "lost_track_buffer": 30,
            "reference_fps": 15,
            "high_conf_det_threshold": 0.5,
            **cfg.get("tracking", {}),
        }
        self.cam_overrides = {
            name: {
                k: v
                for k, v in item.items()
                if k in ("confidence", "interval", "frame_mode", "auto_max", "tile_size", "tile_overlap", "imgsz", "classes", "exclude", "exclude_classes")
            }
            for name, item in cfg["cameras"].items()
        }
        self.storage = StorageManager(
            cfg.get("storage", {}),
            output,
            folder_order=cfg.get("recording", {}).get("folder_order"),
        )

        tracks_cfg = cfg.get("tracks", {})
        csv_path = output / str(tracks_cfg.get("csv", "tracks.csv"))
        self.track_writer = TrackCsvWriter(csv_path) if bool(tracks_cfg.get("enabled", True)) else None
        self.meshtastic = MeshtasticNotifier(cfg)
        self.meshcore = MeshCoreNotifier(cfg)
        expiry_default = max(10.0, float(self.model_cfg.get("interval", 1.0)) * 10.0)
        self.track_ledger = TrackLedger(
            self.track_writer,
            expiry_seconds=float(tracks_cfg.get("expiry_seconds", expiry_default)),
            min_duration_seconds=float(tracks_cfg.get("min_duration_seconds", 0.0)),
            notifier=self.meshtastic,
        )
        self.inference_session = 0
        if self.track_writer is not None:
            LOG.info(
                "Track CSV: %s (expiry=%.1fs, min_duration=%.2fs)",
                csv_path,
                self.track_ledger.expiry_seconds,
                self.track_ledger.min_duration_seconds,
            )

        self.recorders = {
            name: CameraRecorder(
                name,
                cfg,
                output,
                self.storage,
                self.track_ledger,
                lambda: self.inference_session,
            )
            for name in cfg["cameras"]
        }
        self.timelapse = TimelapseScheduler(
            cfg,
            output,
            lambda cam: self.latest.get(cam),
            self.thread_stop,
        )

        self.camera_processes: dict[str, mp.Process] = {}
        self.frame_queues: dict[str, Any] = {}
        self.camera_stop: dict[str, Any] = {}
        self.camera_generation: dict[str, int] = {name: 0 for name in cfg["cameras"]}
        self.camera_active_gen: dict[str, int] = {name: 0 for name in cfg["cameras"]}
        self.camera_status: dict[str, str] = {name: "starting" for name in cfg["cameras"]}
        self.last_camera_restart: dict[str, float] = {name: 0.0 for name in cfg["cameras"]}
        self.camera_started_at: dict[str, float] = {name: 0.0 for name in cfg["cameras"]}
        self.camera_restart_initial = max(1.0, float(cfg.get("health", {}).get("camera_restart_delay_seconds", 5.0)))
        self.camera_restart_backoff: dict[str, float] = {name: self.camera_restart_initial for name in cfg["cameras"]}

        self.infer_process: mp.Process | None = None
        self.inference_ready = False
        self.service_ready = False
        self.infer_started = 0.0
        self.last_infer_heartbeat = 0.0
        self.last_infer_result = 0.0
        self.infer_restart_initial = max(1.0, float(cfg.get("health", {}).get("inference_restart_delay_seconds", 5.0)))
        self.infer_restart_backoff = self.infer_restart_initial
        self.next_inference_restart = 0.0

        self.pending_inference: dict[str, tuple[int, int, float]] = {}
        self.next_infer: dict[str, float] = {name: 0.0 for name in cfg["cameras"]}
        self.last_infer_sequence: dict[str, int] = {name: 0 for name in cfg["cameras"]}
        self.latest: dict[str, FramePacket] = {}
        self.last_frame_seen_at: dict[str, float] = {name: 0.0 for name in cfg["cameras"]}
        self.last_heartbeat = time.monotonic()

    def start_camera(self, name: str) -> None:
        old = self.camera_processes.get(name)
        old_ev = self.camera_stop.get(name)
        if old and old.is_alive():
            return
        if old:
            terminate_process(old, old_ev, grace_sec=2.0)
        close_mp_queue(self.frame_queues.get(name))
        close_mp_queue(self.status_queues.get(name))

        q = self.ctx.Queue(maxsize=2)
        sq = self.ctx.Queue(maxsize=16)
        ev = self.ctx.Event()
        self.camera_generation[name] += 1
        base_gen = self.camera_generation[name] * 1_000_000
        self.camera_active_gen[name] = base_gen

        p = self.ctx.Process(
            target=camera_process,
            args=(name, self.cfg["cameras"][name]["source"], self.cfg, base_gen, ev, q, sq),
            name=f"bipod-camera-{name}",
            daemon=True,
        )
        p.start()
        now = time.monotonic()
        self.frame_queues[name] = q
        self.status_queues[name] = sq
        self.camera_stop[name] = ev
        self.camera_processes[name] = p
        self.camera_status[name] = "connecting"
        self.last_camera_restart[name] = now
        self.camera_started_at[name] = now
        self.last_infer_sequence[name] = 0
        self.next_infer[name] = 0.0
        self.pending_inference.pop(name, None)
        LOG.info("Started camera worker %s pid=%s base_gen=%s", name, p.pid, base_gen)

    def start_inference(self) -> None:
        if self.infer_process and self.infer_process.is_alive():
            return
        if self.infer_process:
            terminate_process(self.infer_process, grace_sec=2.0)
        for q in self.inference_inputs.values():
            close_mp_queue(q)
        close_mp_queue(self.inference_output)

        self.track_ledger.flush(reason="inference_restart")
        self.inference_session += 1

        self.inference_inputs = {name: self.ctx.Queue(maxsize=1) for name in self.recorders}
        self.inference_output = self.ctx.Queue(maxsize=max(4, len(self.recorders) * 4))
        self.inference_ready = False
        self.pending_inference.clear()
        for name in self.recorders:
            self.last_infer_sequence[name] = 0
            self.next_infer[name] = 0.0

        p = self.ctx.Process(
            target=inference_process,
            args=(
                self.model_path,
                self.model_cfg.get("device"),
                self.model_cfg,
                self.track_cfg,
                self.cam_overrides,
                self.inference_inputs,
                self.inference_output,
                self.stop,
            ),
            name="bipod-inference",
            daemon=True,
        )
        p.start()
        now = time.monotonic()
        self.infer_process = p
        self.infer_started = now
        self.last_infer_heartbeat = now
        self.last_infer_result = now
        LOG.info("Started inference worker pid=%s", p.pid)

    def _restart_inference(self, reason: str) -> None:
        now = time.monotonic()
        LOG.error("Restarting inference worker (%s)", reason)
        terminate_process(self.infer_process, grace_sec=3.0)
        self.infer_process = None
        self.inference_ready = False
        self.pending_inference.clear()
        self.track_ledger.flush(reason="inference_restart")
        self.next_inference_restart = now + self.infer_restart_backoff
        self.infer_restart_backoff = min(60.0, self.infer_restart_backoff * 2.0)

    def _drain_status(self) -> None:
        for cam_name, sq in list(self.status_queues.items()):
            while True:
                try:
                    item = sq.get_nowait()
                except (queue.Empty, EOFError, OSError, ValueError):
                    break
                if len(item) == 4:
                    name, msg_gen, status, detail = item
                else:
                    name, status, detail = item
                    msg_gen = self.camera_active_gen.get(cam_name, 0)
                if name not in self.recorders:
                    continue
                if msg_gen < self.camera_active_gen.get(name, 0):
                    LOG.debug(
                        "Ignoring stale status from %s gen=%s (active=%s): %s",
                        name,
                        msg_gen,
                        self.camera_active_gen[name],
                        status,
                    )
                    continue
                previous_gen = self.camera_active_gen.get(name, 0)
                self.camera_active_gen[name] = max(previous_gen, msg_gen)
                if previous_gen and msg_gen > previous_gen:
                    self.track_ledger.finalize_camera(name, f"generation_change {previous_gen}->{msg_gen}")
                self.camera_status[name] = status
                if status in ("disconnected", "worker_error", "disabled"):
                    self.latest.pop(name, None)
                    self.last_frame_seen_at[name] = 0.0
                    self.last_infer_sequence[name] = 0
                    self.next_infer[name] = 0.0
                    self.pending_inference.pop(name, None)
                    self.recorders[name].disconnect(status)
                    self.track_ledger.finalize_camera(name, status)
                    LOG.warning("Camera %s status=%s detail=%s", name, status, detail)
                else:
                    if status in ("connecting", "connected"):
                        self.camera_started_at[name] = time.monotonic()
                    LOG.info("Camera %s status=%s %s", name, status, detail)

    def _drain_inference(self) -> None:
        if self.inference_output is None:
            return
        while True:
            try:
                result = self.inference_output.get_nowait()
            except queue.Empty:
                break
            if not result:
                continue
            tag = result[0]
            if tag == READY_SENTINEL:
                self.inference_ready = True
                self.last_infer_heartbeat = float(result[1])
                LOG.info("Inference worker loaded model and is ready")
                continue
            if tag == HEARTBEAT_SENTINEL:
                self.last_infer_heartbeat = float(result[1])
                continue

            if len(result) >= 8:
                name, generation, sequence, result_time, trigger_classes, trigger_count, tracks, max_conf = result[:8]
            else:
                name, generation, sequence, result_time, trigger_classes, trigger_count, tracks = result[:7]
                max_conf = 0.0

            self.last_infer_heartbeat = result_time
            self.last_infer_result = result_time

            self.pending_inference.pop(name, None)

            packet = self.latest.get(name)
            if packet is None or packet.generation != generation:
                continue

            if trigger_count > 0:
                class_counts: dict[str, int] = {}
                for _, cls in tracks:
                    class_counts[cls] = class_counts.get(cls, 0) + 1
                counts_str = " ".join(
                    f"{cls}={n}" for cls, n in sorted(class_counts.items(), key=lambda x: (-x[1], x[0]))
                )
                LOG.info(
                    "cam=%s seq=%s triggers=%d best=%s@%.2f | %s",
                    name,
                    sequence,
                    trigger_count,
                    trigger_classes[0] if trigger_classes else "?",
                    max_conf,
                    counts_str,
                )

            self.recorders[name].note_inference(
                generation,
                packet.generation,
                (name, generation, sequence, result_time, trigger_classes, trigger_count, tracks, max_conf),
            )
            self.track_ledger.update(
                name,
                self.inference_session,
                tracks,
                result_time,
                trigger_classes=trigger_classes if trigger_count > 0 else None,
            )

    def _dispatch_inference(self, name: str, packet: FramePacket, pending_timeout: float) -> None:
        if not self.inference_ready:
            return
        iq = self.inference_inputs.get(name)
        if iq is None:
            return
        now = time.monotonic()
        pending = self.pending_inference.get(name)
        if pending is not None:
            if now - pending[2] > pending_timeout:
                LOG.warning("Clearing stale pending inference request for %s (seq=%s)", name, pending[1])
                self.pending_inference.pop(name, None)
            else:
                return

        cam_interval = self.cam_overrides.get(name, {}).get("interval", self.model_cfg.get("interval", 1.0))
        interval = max(0.1, float(cam_interval))
        if packet.sequence <= self.last_infer_sequence[name] or packet.timestamp < self.next_infer[name]:
            return

        if iq.full():
            return
        try:
            iq.put_nowait((name, packet.generation, packet.sequence, packet.timestamp, packet.frame))
        except (queue.Full, ValueError, OSError):
            return

        self.pending_inference[name] = (packet.generation, packet.sequence, now)
        self.last_infer_sequence[name] = packet.sequence
        self.next_infer[name] = packet.timestamp + interval

    def run(self) -> None:
        if hasattr(faulthandler, "register") and hasattr(signal, "SIGUSR1"):
            faulthandler.register(signal.SIGUSR1, all_threads=True)

        for name in self.recorders:
            self.start_camera(name)
        self.start_inference()


        LOG.warning(
            "TIMELAPSE DIAGNOSTIC: startup enabled=%s interval=%s output=%s cameras=%s",
            self.timelapse.enabled,
            self.timelapse.global_interval,
            self.timelapse.output_dir,
            list(self.cfg["cameras"].keys()),
        )

        if self.timelapse.enabled:
            for name in self.cfg["cameras"]:
                self.timelapse.configure_camera(
                    name,
                    self.cfg["cameras"][name].get("timelapse"),
                )

            self.timelapse.start()
        else:
            LOG.error(
                "TIMELAPSE DIAGNOSTIC: startup skipped because enabled=False"
            )



        health_cfg = self.cfg.get("health", {})
        health_interval = max(5, int(health_cfg.get("interval_seconds", 30)))
        model_load_timeout = max(15.0, float(health_cfg.get("model_load_timeout_seconds", 180.0)))
        inference_timeout = max(15.0, float(health_cfg.get("inference_timeout_seconds", 90.0)))
        camera_frame_timeout = max(10.0, float(health_cfg.get("camera_frame_timeout_seconds", 45.0)))
        stable_reset = max(5.0, float(self.cfg.get("reconnection", {}).get("stable_connection_reset", 60.0)))
        pending_expire = max(5.0, min(inference_timeout * 0.5, 10.0))
        last_health = 0.0

        storage_thread = threading.Thread(
            target=self.storage.run,
            args=(self.thread_stop,),
            name="storage-manager",
            daemon=True,
        )
        storage_thread.start()
        self.meshtastic.start()
        self.meshcore.start()

        try:
            while not self.stop.is_set():
                self._drain_status()
                now = time.monotonic()

                for name, proc in list(self.camera_processes.items()):
                    try:
                        seen_at = self.last_frame_seen_at.get(name, 0.0)
                        stale_since = seen_at if seen_at > 0 else self.camera_started_at[name]
                        age = now - stale_since if stale_since > 0 else 0.0
                        camera_stale = (
                            proc.is_alive()
                            and age > camera_frame_timeout
                            and self.camera_status[name] in ("connected", "connecting", "starting")
                        )
                        restart_due = now - self.last_camera_restart[name] >= self.camera_restart_backoff[name]
                        if (not proc.is_alive() or camera_stale) and restart_due:
                            LOG.error(
                                "Camera process %s unhealthy (alive=%s stale=%s exit=%s); restarting",
                                name,
                                proc.is_alive(),
                                camera_stale,
                                proc.exitcode,
                            )
                            self.recorders[name].disconnect("camera_process_restart")
                            self.track_ledger.finalize_camera(name, "camera_process_restart")
                            self.latest.pop(name, None)
                            self.last_frame_seen_at[name] = 0.0
                            self.pending_inference.pop(name, None)
                            if proc.is_alive():
                                terminate_process(
                                    proc,
                                    self.camera_stop.get(name),
                                    grace_sec=1.0,
                                    force_immediately=False,
                                )
                            self.camera_restart_backoff[name] = min(60.0, self.camera_restart_backoff[name] * 2.0)
                            self.start_camera(name)

                        q = self.frame_queues.get(name)
                        if q is not None:
                            newest = None
                            while True:
                                try:
                                    newest = q.get_nowait()
                                except queue.Empty:
                                    break
                            if newest is not None:
                                _n, generation, sequence, timestamp, frame = newest
                                if generation >= self.camera_active_gen[name]:
                                    self.camera_active_gen[name] = generation
                                    packet = FramePacket(frame, timestamp, sequence, generation)
                                    previous = self.latest.get(name)
                                    if previous is None or generation != previous.generation or sequence > previous.sequence:
                                        if (
                                            self.camera_status[name] == "connected"
                                            and now - self.camera_started_at[name] >= stable_reset
                                        ):
                                            self.camera_restart_backoff[name] = self.camera_restart_initial
                                        self.latest[name] = packet
                                        self.last_frame_seen_at[name] = now
                                        self.recorders[name].consume(packet)
                                        self._dispatch_inference(name, packet, pending_expire)
                    except Exception:
                        LOG.exception("Error handling camera health/restart for %s", name)

                self._drain_inference()

                if self.inference_ready and not self.service_ready:
                    sd_notify(f"READY=1\nSTATUS=Bipod Live v{VERSION} running")
                    self.service_ready = True

                now = time.monotonic()
                if self.infer_process is None:
                    if now >= self.next_inference_restart:
                        self.start_inference()
                elif not self.infer_process.is_alive():
                    exitcode = self.infer_process.exitcode
                    self.infer_process = None
                    self.inference_ready = False
                    self.pending_inference.clear()
                    self.next_inference_restart = now + self.infer_restart_backoff
                    self.infer_restart_backoff = min(60.0, self.infer_restart_backoff * 2.0)
                    LOG.error(
                        "Inference process exited (code=%s); scheduling restart in %.1fs",
                        exitcode,
                        self.next_inference_restart - now,
                    )
                else:
                    if not self.inference_ready and (now - self.infer_started) > model_load_timeout:
                        self._restart_inference(f"model load timeout after {now - self.infer_started:.1f}s")
                    elif self.inference_ready:
                        pending_ages = [now - p[2] for p in self.pending_inference.values()]
                        max_pending_age = max(pending_ages) if pending_ages else 0.0
                        hb_age = now - self.last_infer_heartbeat
                        if max_pending_age > inference_timeout:
                            self._restart_inference(f"inference request stalled for {max_pending_age:.1f}s")
                        elif hb_age > inference_timeout:
                            self._restart_inference(f"inference heartbeat stalled for {hb_age:.1f}s")
                        elif (now - self.infer_started) > 60.0:
                            self.infer_restart_backoff = self.infer_restart_initial

                if now - last_health >= health_interval:
                    last_health = now
                    self.track_ledger.expire(now)
                    statuses = {
                        n: {
                            "status": self.camera_status[n],
                            "pid": self.camera_processes[n].pid if n in self.camera_processes else None,
                            "alive": self.camera_processes[n].is_alive() if n in self.camera_processes else False,
                            "recording": self.recorders[n].writer is not None,
                            "rec_errors": self.recorders[n].error_count,
                            "last_frame_age": round(now - self.last_frame_seen_at[n], 1)
                            if self.last_frame_seen_at.get(n, 0.0) > 0
                            else None,
                            "last_inference_age": round(now - self.recorders[n].inference_at, 1)
                            if self.recorders[n].inference_at
                            else None,
                        }
                        for n in self.recorders
                    }
                    memory: Any = "unavailable"
                    try:
                        import psutil

                        parent = psutil.Process(os.getpid())
                        rss = parent.memory_info().rss
                        child_rss = sum(
                            child.memory_info().rss
                            for child in parent.children(recursive=True)
                            if child.is_running()
                        )
                        memory = {
                            "supervisor_mb": round(rss / 1048576, 1),
                            "children_mb": round(child_rss / 1048576, 1),
                            "total_mb": round((rss + child_rss) / 1048576, 1),
                        }
                    except ImportError:
                        pass
                    except Exception:
                        LOG.debug("Resource snapshot failed", exc_info=True)

                    acct = self.storage.disk_accounting()
                    LOG.info(
                        "Health snapshot: cameras=%s infer_ready=%s infer_pid=%s pending=%d "
                        "archive_bytes=%d partial_bytes=%d disk_free=%d memory=%s",
                        statuses,
                        self.inference_ready,
                        self.infer_process.pid if self.infer_process else None,
                        len(self.pending_inference),
                        acct["indexed_bytes"],
                        acct["partial_bytes"],
                        acct["disk_free_bytes"],
                        memory,
                    )

                if now - self.last_heartbeat >= 10.0:
                    sd_notify(f"WATCHDOG=1\nSTATUS=Bipod Live v{VERSION} operational")
                    self.last_heartbeat = now

                self.stop.wait(0.02)
        finally:
            self.thread_stop.set()
            self.stop.set()
            self.timelapse.stop()
            for name, proc in list(self.camera_processes.items()):
                terminate_process(proc, self.camera_stop.get(name), grace_sec=5.0)
            terminate_process(self.infer_process, grace_sec=5.0)
            for recorder in self.recorders.values():
                recorder.close()
            self.meshtastic.stop()
            self.meshcore.stop()
            storage_thread.join(timeout=5.0)
            self.track_ledger.flush(reason="shutdown")
            if not storage_thread.is_alive():
                self.storage.cleanup_once()
                self.storage.close()
            else:
                LOG.warning("Storage manager thread did not exit within timeout; skipping final cleanup")
            for q in (
                list(self.frame_queues.values())
                + list(self.status_queues.values())
                + list(self.inference_inputs.values())
                + [self.inference_output]
            ):
                close_mp_queue(q)
            sd_notify(f"STOPPING=1\nSTATUS=Bipod Live v{VERSION} stopped")


def _test_embed_container_metadata(out_dir: Path) -> None:
    """Regression: embed_mp4_tags writes \xa9cmt, is unsupported on .mkv, and
    reports a pre-embed SHA that differs from the post-embed SHA.

    Skips gracefully if av / mutagen / the ffmpeg encoder are unavailable —
    this is a best-effort self-test, not a hard gate on environment features.
    """
    fmod = _load_forensics_module({"forensics": {"enabled": True}})
    if fmod is None or not hasattr(fmod, "embed_mp4_tags"):
        print("  [selftest] embed_mp4_tags unavailable; skipping")
        return
    try:
        import av  # type: ignore
    except ImportError:
        print("  [selftest] av unavailable; skipping embed test")
        return
    try:
        import mutagen  # noqa: F401
    except ImportError:
        print("  [selftest] mutagen unavailable; skipping embed test")
        return

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "selftest_embed.mp4"
    if mp4_path.exists():
        try:
            mp4_path.unlink()
        except OSError:
            pass

    try:
        with av.open(str(mp4_path), "w") as container:
            stream = container.add_stream("mpeg4", rate=1)
            stream.width = 32
            stream.height = 32
            stream.pix_fmt = "yuv420p"
            frame = av.VideoFrame.from_ndarray(
                np.zeros((32, 32, 3), dtype=np.uint8), format="bgr24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    except Exception as exc:
        print(
            f"  [selftest] could not create test MP4 "
            f"({type(exc).__name__}: {exc}); skipping"
        )
        try:
            mp4_path.unlink()
        except OSError:
            pass
        return

    result = fmod.embed_mp4_tags(str(mp4_path), {
        "event_id": "selftest-event",
        "software_version": "selftest",
        "origin": {"site": "s", "operator": "o", "location": "l"},
    })
    assert result["ok"], result
    from mutagen.mp4 import MP4
    tags = MP4(str(mp4_path))
    assert (tags.get("\xa9cmt") or [""])[0] == "selftest-event", tags.get("\xa9cmt")
    assert result["pre_embed_sha256"] != fmod.compute_file_sha256(str(mp4_path))
    mkv_result = fmod.embed_mp4_tags(str(out_dir / "x.mkv"), {"event_id": "x"})
    assert not mkv_result["ok"] and mkv_result["reason"].startswith("unsupported_container"), mkv_result
    try:
        mp4_path.unlink()
    except OSError:
        pass
def run_self_test() -> int:
    """Run built-in self-tests for core reliability primitives."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="bipod-selftest-") as tmpdir:
        out = Path(tmpdir)
        valid_cfg = {
            "timezone": DEFAULT_TZ_POSIX,
            "cameras": {"cam1": {"source": 0, "exclude": ["cat"]}},
            "detection": {
                "confidence": 0.4,
                "confidence_floor": 0.25,
                "tile_size": 640,
                "tile_overlap": 128,
                "classes": ["person", "car", "bird"],
                "exclude": ["dog"],
            },
            "recording": {"folder_order": ["label", "date", "camera"]},
            "storage": {"cleanup_trigger_percent": 95, "cleanup_target_percent": 85},
        }
        validate_config(valid_cfg)

        # Junk filter sanity
        assert is_junk_frame(np.zeros((480, 640, 3), dtype=np.uint8)) is not None
        assert is_junk_frame(np.full((480, 640, 3), 128, dtype=np.uint8)) is not None
        # Deterministic non-junk frame: half bright, half dark, with a diagonal edge.
        # Random noise is flaky here — after the 64x64 INTER_AREA downsample in
        # is_junk_frame, per-block std can dip below the 5.0 threshold by chance.
        _selftest_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        _selftest_frame[:, :320] = 220
        _selftest_frame[:, 320:] = 40
        cv2.line(_selftest_frame, (0, 0), (640, 480), (128, 128, 128), 5)
        assert is_junk_frame(_selftest_frame) is None, (
            "half-bright/half-dark frame should not be classified as junk"
        )

        # Priority label + default folder_order (label/date/camera) + anti-collision
        assert build_event_label({"car", "person"}) == "person+car"
        assert build_event_label({"truck", "person"}) == "person+truck"
        assert build_event_label(set()) == "unclassified"
        tmp_p, final_p = _build_event_paths(out, "cam1", "abcd1234", "person+car", "20261208_080000", "2026-12-08")
        assert final_p.relative_to(out).parts[:3] == ("person+car", "2026-12-08", "cam1"), final_p
        final_p.write_bytes(b"existing")
        _tmp_p2, final_p2 = _build_event_paths(out, "cam1", "abcd1234", "person+car", "20261208_080000", "2026-12-08")
        assert final_p2.name.endswith("_001.mp4"), final_p2.name

        # Custom folder_order (date/camera/label)
        _t_dcl, f_dcl = _build_event_paths(
            out, "cam1", "id2", "bird", "20261208_090000", "2026-12-08", ["date", "camera", "label"]
        )
        assert f_dcl.relative_to(out).parts[:3] == ("2026-12-08", "cam1", "bird"), f_dcl

        # Class allow/exclude precedence:
        # 1. Individual exclude overrides global allow
        # 2. Individual allow overrides global exclude
        import supervision as sv

        sample_det = sv.Detections(
            xyxy=np.array([[0, 0, 10, 10], [10, 10, 20, 20], [20, 20, 30, 30]], dtype=np.float32),
            confidence=np.array([0.9, 0.8, 0.7], dtype=np.float32),
            class_id=np.array([0, 2, 14], dtype=int),
        )
        id_map = {0: "person", 2: "car", 14: "bird"}
        f1 = _filter_detections_by_policy(
            sample_det, id_map, global_allow=["person", "car"], cam_exclude=["person"]
        )
        assert list(f1.class_id) == [2], list(f1.class_id)
        f2 = _filter_detections_by_policy(
            sample_det, id_map, global_exclude=["bird", "car"], has_cam_allow=True, cam_allow=["bird"]
        )
        assert list(f2.class_id) == [14], list(f2.class_id)

        # Stationary vehicle suppression
        sf = StationaryFilter(iou_thresh=0.75, min_move_ratio=0.06, anchor_ttl_sec=120.0, hold_sec=8.0)
        box = np.array([100.0, 100.0, 300.0, 250.0], dtype=np.float32)
        assert sf.should_trigger("cam1", 1, "car", box, 1920, 100.0) is False
        assert sf.should_trigger("cam1", 1, "car", box, 1920, 109.0) is False
        assert sf.should_trigger("cam1", 2, "car", box, 1920, 110.0) is False
        moved = np.array([500.0, 100.0, 700.0, 250.0], dtype=np.float32)
        assert sf.should_trigger("cam1", 3, "car", moved, 1920, 111.0) is False
        assert sf.should_trigger("cam1", 3, "car", moved + 200.0, 1920, 112.0) is True

        # Tiling geometry
        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        tiles = list(make_tiles(blank, 640, 128))
        assert len(tiles) >= 6, f"Expected >=6 tiles for 1080p, got {len(tiles)}"

        # Partial recovery & preservation
        good_partial = out / "cam1_20260101_000001_aaaaaaaaaaaa.partial.mp4"
        vw = cv2.VideoWriter(str(good_partial), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
        for _ in range(15):
            vw.write(np.zeros((64, 64, 3), dtype=np.uint8))
        vw.release()
        if not good_partial.exists() or good_partial.stat().st_size < 4096:
            good_partial.write_bytes(b"\x00" * 8192)

        corrupt_partial = out / "cam1_20260101_000002_bbbbbbbbbbbb.partial.mp4"
        corrupt_partial.write_bytes(b"corrupt-partial-evidence")

        sm = StorageManager({"enabled": True, "max_size_gb": 1, "minimum_free_disk_gb": 0}, out)
        assert corrupt_partial.exists(), "Corrupt/small partial should be preserved"
        acct = sm.disk_accounting()
        assert acct["partial_bytes"] >= len(b"corrupt-partial-evidence")
        sm.close()

        # Recorder isolation + structured folder output
        sm2 = StorageManager({"enabled": True, "max_size_gb": 1, "minimum_free_disk_gb": 0}, out)
        ledger2 = TrackLedger(TrackCsvWriter(out / "tracks2.csv"), expiry_seconds=5.0)
        rec = CameraRecorder("cam1", valid_cfg, out, sm2, ledger2, lambda: 1)
        rec.note_inference(1, 1, ("cam1", 1, 1, time.monotonic(), ["person"], 1, [(7, "person")], 0.9))
        pkt = FramePacket(np.zeros((64, 64, 3), dtype=np.uint8), time.monotonic(), 1, 1)
        rec.consume(pkt)
        rec.close()
        ledger2.flush(reason="selftest")
        sm2.close()

        # Track ledger -> CSV export
        csv_path = out / "tracks.csv"
        ledger = TrackLedger(TrackCsvWriter(csv_path), expiry_seconds=5.0)
        t0 = time.monotonic()
        ledger.update("cam1", 1, [(7, "person"), (8, "car")], t0)
        ledger.update("cam1", 1, [(7, "person")], t0 + 1.0)
        ledger.update("cam1", 1, [], t0 + 10.0)
        ledger.flush(reason="selftest")
        rows = csv_path.read_text(encoding="utf-8").splitlines()
        assert rows[0].split(",")[:4] == ["camera", "session", "track_id", "object_class"], rows[0]
        assert len(rows) == 3, rows
        person_row = next(r for r in rows[1:] if r.startswith("cam1,1,7,person"))
        assert person_row.split(",")[6] == "1.0", person_row
        assert any(r.startswith("cam1,1,8,car") for r in rows[1:]), rows

        # StorageManager cleanup & .protect preservation
        sm3 = StorageManager(
            {
                "enabled": True,
                "max_size_gb": 0.00001,
                "minimum_free_disk_gb": 0,
                "cleanup_trigger_percent": 90,
                "cleanup_target_percent": 50,
                "retention_days": 30,
            },
            out,
        )
        old_ev = out / "cam1_20260101_000010_cccccccccccc.mp4"
        prot_ev = out / "cam1_20260101_000011_dddddddddddd.mp4"
        old_ev.write_bytes(b"\x00" * 16384)
        prot_ev.write_bytes(b"\x00" * 16384)
        prot_ev.with_suffix(".mp4.protect").write_text("keep", encoding="utf-8")
        sm3.register({"id": "cccccccccccc", "camera": "cam1", "path": str(old_ev), "started": "2026-01-01T00:00:10+00:00", "ended": "2026-01-01T00:00:20+00:00", "duration": 10.0, "label": "person"})
        sm3.register({"id": "dddddddddddd", "camera": "cam1", "path": str(prot_ev), "started": "2026-01-01T00:00:11+00:00", "ended": "2026-01-01T00:00:21+00:00", "duration": 10.0, "label": "person"})
        sm3.cleanup_once()
        assert not old_ev.exists(), "Old unprotected event above quota should be deleted"
        assert prot_ev.exists(), "Protected event must not be deleted"
        sm3.close()

    try:
        _test_embed_container_metadata(out)
    except Exception as _emb_exc:
        print(f"  [selftest] embed test FAILED: {_emb_exc}", file=sys.stderr)
        raise

    print(f"Bipod Live v{VERSION} built-in self-test PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Bipod Live v{VERSION} supervised event recorder")
    parser.add_argument("-c", "--config", default="config.yaml")
    parser.add_argument("--backend", choices=["auto", "ov", "rtx", "rknn", "vulkan"], default=None, help="override detection.backend")
    parser.add_argument("--check-config", action="store_true", help="validate config and model path then exit")
    parser.add_argument("--self-test", action="store_true", help="run built-in reliability self-tests then exit")
    parser.add_argument("--version", action="version", version=f"Bipod Live {VERSION}")
    args = parser.parse_args()

    if args.self_test:
        logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
        return run_self_test()

    config_path = resolve_path(args.config)
    cfg = load_config(config_path)
    validate_config(cfg)
    active_tz = apply_timezone(cfg.get("timezone"))

    if args.backend:
        cfg.setdefault("detection", {})["backend"] = args.backend

    model_path = resolve_path(cfg.get("detection", {}).get("model", "models/yolo26s_openvino_model"))
    output = resolve_path(cfg.get("recording", {}).get("output_dir", "Bipod_Events"))
    output.mkdir(parents=True, exist_ok=True)

    log_cfg = cfg.get("logging", {})
    level = getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        from logging.handlers import RotatingFileHandler

        handlers.append(
            RotatingFileHandler(
                output / "bipod.log",
                maxBytes=int(log_cfg.get("max_bytes", 10_000_000)),
                backupCount=int(log_cfg.get("backup_count", 5)),
                encoding="utf-8",
            )
        )
    except OSError:
        print("Warning: file logging unavailable; using console only", file=sys.stderr)

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(processName)s %(threadName)s %(message)s",
        handlers=handlers,
    )

    if args.check_config:
        model_note = "present" if model_path.exists() else "NOT FOUND (install the configured model before starting)"
        print(
            f"Configuration OK (Bipod Live v{VERSION})\n"
            f"Config: {config_path}\n"
            f"Backend: {cfg.get('detection', {}).get('backend', 'auto')}\n"
            f"Model: {model_path} [{model_note}]\n"
            f"Output: {output}\n"
            f"Folder order: {cfg.get('recording', {}).get('folder_order', DEFAULT_FOLDER_ORDER)}\n"
            f"Timezone: {active_tz}\n"
            f"Cameras: {len(cfg['cameras'])}\n"
            f"Timelapse: {'enabled' if cfg.get('timelapse', {}).get('enabled') else 'disabled'}\n"
            f"Forensics: {'enabled' if cfg.get('forensics', {}).get('enabled', True) else 'disabled'}"
        )
        return 0

    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")

    mp.freeze_support()
    supervisor = Supervisor(cfg, model_path, output)

    shutdown_state = {"requested": False}

    def request_stop(signum, _frame):
        if not shutdown_state["requested"]:
            shutdown_state["requested"] = True
            LOG.info("Shutdown requested (signal %s) — press Ctrl+C again to force exit", signum)
            supervisor.stop.set()
            supervisor.thread_stop.set()
        else:
            LOG.warning("Forced exit requested on repeated signal %s", signum)
            for proc in list(supervisor.camera_processes.values()):
                force_kill_tree(proc)
            force_kill_tree(supervisor.infer_process)
            os._exit(1)

    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, request_stop)

    try:
        supervisor.run()
    except KeyboardInterrupt:
        LOG.info("Interrupted by keyboard; shutting down")
        supervisor.stop.set()
        supervisor.thread_stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
