"""Camera capture, MJPEG stream reading, and junk-frame filtering."""
from __future__ import annotations

import logging
import multiprocessing as mp
import struct
import sys
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from modules.config import VERSION
from modules.process import _ignore_worker_sigint, _isolate_process_group, put_latest

LOG = logging.getLogger("bipod")


@dataclass
class FramePacket:
    frame: np.ndarray
    timestamp: float
    sequence: int
    generation: int
    captured_at_wall: float | None = None


def _jpeg_shape(jpg: bytes) -> tuple[int, int, int] | None:
    """Parse (height, width, 3) from JPEG SOF marker bytes without full decode."""
    n = len(jpg)
    if n < 4 or jpg[0] != 0xFF or jpg[1] != 0xD8:
        return None
    i = 2
    while i < n - 1:
        if jpg[i] != 0xFF:
            i += 1
            continue
        while i < n and jpg[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = jpg[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if marker == 0xDA:
            break
        if i + 2 > n:
            break
        seg_len = struct.unpack_from(">H", jpg, i)[0]
        if seg_len < 2 or i + seg_len > n:
            break
        if marker in (
            0xC0,
            0xC1,
            0xC2,
            0xC3,
            0xC5,
            0xC6,
            0xC7,
            0xC9,
            0xCA,
            0xCB,
            0xCD,
            0xCE,
            0xCF,
        ):
            if seg_len >= 7:
                height, width = struct.unpack_from(">HH", jpg, i + 3)
                if height > 0 and width > 0:
                    return (int(height), int(width), 3)
            return None
        i += seg_len
    return None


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


class HttpMjpegStream:
    """Lightweight HTTP MJPEG / multipart stream reader for endpoints like :81/stream."""

    def __init__(self, url: str, open_timeout_sec: float = 10.0, read_timeout_sec: float = 10.0) -> None:
        self.url = url
        self.open_timeout_sec = max(1.0, open_timeout_sec)
        self.read_timeout_sec = max(1.0, read_timeout_sec)
        self._resp = None
        self._buf = bytearray()
        self._opened = False
        self.last_jpeg: bytes | None = None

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

    def read_jpeg(self) -> tuple[bool, bytes | None]:
        """Read the next complete raw JPEG packet from the multipart stream."""
        self.last_jpeg = None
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
                        if len(jpg) >= 4:
                            self.last_jpeg = jpg
                            return True, jpg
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

    def read(self) -> tuple[bool, np.ndarray | None]:
        while True:
            ok, jpg = self.read_jpeg()
            if not ok or jpg is None:
                return False, None
            arr = np.frombuffer(jpg, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None and frame.size > 0:
                self.last_jpeg = jpg
                return True, frame
            self.last_jpeg = None

    def release(self) -> None:
        self._opened = False
        self.last_jpeg = None
        self._buf.clear()
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None


def camera_process(
    name: str,
    source: Any,
    cfg: dict[str, Any],
    initial_generation: int,
    stop_event: Any,
    output: mp.Queue,
    status: mp.Queue,
    want_frame: Any | None = None,
) -> None:
    """Isolated camera capture/reconnect loop with demand/cadence-gated JPEG serialization."""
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

    cam_cfg = cfg.get("cameras", {}).get(name, {})
    cam_cfg = cam_cfg if isinstance(cam_cfg, dict) else {}
    global_jf = cfg.get("junk_filter", {}) if isinstance(cfg.get("junk_filter"), dict) else {}
    cam_jf = cam_cfg.get("junk_filter")
    cam_jf = cam_jf if isinstance(cam_jf, dict) else {}
    junk_enabled = bool(cam_jf.get("enabled", global_jf.get("enabled", True)))
    junk_min_resolution = int(cam_jf.get("min_resolution", global_jf.get("min_resolution", 120)))
    junk_log_interval = max(1.0, float(cam_jf.get("log_interval_seconds", global_jf.get("log_interval_seconds", 60.0))))

    det_interval = max(0.05, float(cam_cfg.get("interval", cfg.get("detection", {}).get("interval", 1.0))))
    rec_fps = max(0.0, float(cfg.get("recording", {}).get("fps", 0.0)))
    target_emit_hz = max(rec_fps, 1.0 / det_interval)
    min_emit_interval = 1.0 / target_emit_hz if target_emit_hz > 0 else 0.0
    last_emit_at = 0.0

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
                    is_local_device = (isinstance(source, int) and not isinstance(source, bool)) or (
                        not is_http
                        and not is_rtsp
                        and (src_str.isdigit() or src_str.startswith("/dev/video"))
                    )
                    open_source = int(src_str) if (is_local_device and src_str.isdigit()) else source

                    if is_rtsp:
                        backend = cv2.CAP_FFMPEG
                    elif is_local_device:
                        if sys.platform == "win32":
                            backend = cv2.CAP_DSHOW
                        elif sys.platform.startswith("linux"):
                            backend = cv2.CAP_V4L2
                        else:
                            backend = cv2.CAP_ANY
                    else:
                        backend = cv2.CAP_ANY

                    vcap = cv2.VideoCapture()
                    opened = False
                    try:
                        opened = bool(
                            vcap.open(
                                open_source,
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
                            opened = bool(vcap.open(open_source, backend))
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
                last_emit_at = 0.0
                connected_at = time.monotonic()
                put_latest(status, (name, generation, "connected", f"generation={generation}"))

            restart_worker = False
            needs_decode = junk_enabled or frozen_timeout > 0
            if isinstance(cap, HttpMjpegStream) and not needs_decode:
                ok_jpg, raw_jpeg = cap.read_jpeg()
                now = time.monotonic()
                wall_now = time.time()
                if not ok_jpg or raw_jpeg is None:
                    failed += 1
                    if failed < max_failed:
                        if stop_event.wait(0.05):
                            break
                        continue
                    reason = "consecutive read failures"
                else:
                    failed = 0
                    reason = ""
                    shape = _jpeg_shape(raw_jpeg)
                    if shape is None:
                        decoded = cv2.imdecode(np.frombuffer(raw_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if decoded is None or decoded.size == 0:
                            failed += 1
                            if failed < max_failed:
                                if stop_event.wait(0.05):
                                    break
                                continue
                            reason = "consecutive read failures"
                        else:
                            shape = decoded.shape

                    if shape is not None:
                        frame_size = (int(shape[1]), int(shape[0]))
                        if stream_size is None:
                            stream_size = frame_size
                        elif frame_size != stream_size:
                            reason = (
                                f"resolution changed from {stream_size[0]}x{stream_size[1]} "
                                f"to {frame_size[0]}x{frame_size[1]}"
                            )
                            restart_worker = True
                        else:
                            sequence += 1
                            if now - connected_at >= stable_reset:
                                delay = initial
                            if want_frame is not None:
                                should_emit = bool(want_frame.is_set())
                            else:
                                should_emit = (now - last_emit_at) >= min_emit_interval
                            if should_emit:
                                last_emit_at = now
                                if want_frame is not None:
                                    want_frame.clear()
                                put_latest(
                                    output,
                                    (
                                        name,
                                        generation,
                                        sequence,
                                        now,
                                        raw_jpeg,
                                        wall_now,
                                        shape,
                                    ),
                                )
                            continue
            else:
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
                        if now - connected_at >= stable_reset:
                            delay = initial

                        if want_frame is not None:
                            should_emit = bool(want_frame.is_set())
                        else:
                            should_emit = (now - last_emit_at) >= min_emit_interval

                        if should_emit:
                            raw_jpeg = cap.last_jpeg if isinstance(cap, HttpMjpegStream) else None
                            if raw_jpeg is not None:
                                payload_bytes = raw_jpeg
                            else:
                                _enc_ok, _jpg = cv2.imencode(
                                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85]
                                )
                                if not _enc_ok:
                                    continue
                                payload_bytes = _jpg.tobytes()

                            last_emit_at = now
                            if want_frame is not None:
                                want_frame.clear()
                            put_latest(
                                output,
                                (
                                    name,
                                    generation,
                                    sequence,
                                    now,
                                    payload_bytes,
                                    wall_now,
                                    frame.shape,
                                ),
                            )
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
