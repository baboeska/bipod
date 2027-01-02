"""Event-gated sidecar audio capture and FFmpeg duration/CFR helpers."""
from __future__ import annotations

import functools as _functools
import json as _json
import logging
import math as _math
import os
import re
import subprocess
import sys
import tempfile
import threading
import urllib.request as _urllib_request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modules.config import VERSION, safe_name

LOG = logging.getLogger("bipod")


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


@_functools.lru_cache(maxsize=1)
def _detect_default_windows_dshow_mic() -> str | None:
    """Return the first DirectShow audio input device name reported by FFmpeg."""
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    in_audio_section = False
    for line in output.splitlines():
        if "DirectShow audio devices" in line:
            in_audio_section = True
            continue
        if "DirectShow video devices" in line:
            in_audio_section = False
            continue
        match = re.search(r'"([^"]+)"\s*\(audio\)', line)
        if match:
            return match.group(1)
        if in_audio_section and "Alternative name" not in line:
            quoted = re.search(r'"([^"]+)"', line)
            if quoted:
                return quoted.group(1)
    return None


@_functools.lru_cache(maxsize=1)
def _detect_default_linux_alsa_plughw() -> str | None:
    """Return the first ALSA capture device as plughw:<card>,<device> when available."""
    try:
        proc = subprocess.run(
            ["arecord", "-l"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    for line in output.splitlines():
        match = re.search(r"\bcard\s+(\d+):.*?\bdevice\s+(\d+):", line)
        if match:
            return f"plughw:{match.group(1)},{match.group(2)}"
    return None


def resolve_camera_audio_cfg(cam_cfg: dict[str, Any], root_cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Return effective audio config for a camera, falling back to host onboard mic."""
    raw_cam_audio = cam_cfg.get("audio")
    cam_audio = raw_cam_audio if isinstance(raw_cam_audio, dict) else {}

    if cam_audio.get("enabled") is False:
        return None

    if str(cam_audio.get("url", "")).strip():
        return cam_audio if cam_audio.get("enabled", True) else None

    raw_host = root_cfg.get("host_audio")
    host_audio = raw_host if isinstance(raw_host, dict) else {}
    explicit_host_source = str(cam_audio.get("source", "")).strip().lower() in (
        "host_mic",
        "local",
        "mic",
    )
    if not host_audio.get("enabled", False) and not explicit_host_source:
        return None

    return {
        "format": "wav",
        "sample_rate": 16000,
        "channels": 1,
        "offset_s": 0.0,
        "bitrate": "64k",
        "read_timeout_seconds": 15.0,
        "pts_deadband": 0.02,
        "pts_min_ratio": 0.70,
        "pts_max_ratio": 1.40,
        **host_audio,
        **cam_audio,
        "enabled": True,
        "source": "host_mic",
    }


def _build_host_mic_ffmpeg_cmd(
    audio_cfg: dict[str, Any],
    out_path: Path,
    *,
    device_override: str | None = None,
) -> list[str]:
    device = str(device_override if device_override is not None else audio_cfg.get("device", "")).strip()
    fmt = str(audio_cfg.get("format", "wav")).strip().lower()
    sample_rate = max(8000, int(audio_cfg.get("sample_rate", 16000)))
    channels = max(1, int(audio_cfg.get("channels", 1)))

    if sys.platform == "win32":
        input_fmt = str(audio_cfg.get("input_format", "dshow")).strip() or "dshow"
        if not device:
            device = _detect_default_windows_dshow_mic() or ""
        if not device:
            raise ValueError(
                "No Windows DirectShow microphone found; set host_audio.device or camera audio.device"
            )
        input_spec = device if device.startswith("audio=") else f"audio={device}"
    elif sys.platform.startswith("linux"):
        input_fmt = str(audio_cfg.get("input_format", "alsa")).strip() or "alsa"
        input_spec = device or "default"
    else:
        input_fmt = str(audio_cfg.get("input_format", "avfoundation")).strip() or "avfoundation"
        input_spec = device or ":0"

    out_fmt = "s16le" if fmt in ("s16le", "pcm") else fmt
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        input_fmt,
        "-i",
        input_spec,
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-f",
        out_fmt,
        str(out_path),
    ]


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
    """Event-gated audio sidecar recorder supporting HTTP streams and host onboard mic."""

    def __init__(self, audio_cfg: dict[str, Any], out_path: Path) -> None:
        self.cfg = audio_cfg
        self.out_path = out_path
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._proc_lock = threading.Lock()

    def _use_host_mic(self) -> bool:
        if str(self.cfg.get("url", "")).strip():
            return False
        source = str(self.cfg.get("source", "")).strip().lower()
        return source in ("host_mic", "local", "mic") or bool(str(self.cfg.get("device", "")).strip())

    def start(self) -> None:
        self._stop.clear()
        target = self._run_host_mic if self._use_host_mic() else self._run
        LOG.info("Starting temporary event audio capture")
        self._thread = threading.Thread(target=target, name="nvr-audio-rx", daemon=True)
        self._thread.start()

    def _spawn_and_wait_host_mic(self, device_override: str | None = None) -> tuple[int, str]:
        cmd = _build_host_mic_ffmpeg_cmd(self.cfg, self.out_path, device_override=device_override)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        with self._proc_lock:
            self._proc = proc
            if self._stop.is_set() and proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.write(b"q\n")
                        proc.stdin.flush()
                except OSError:
                    pass
        LOG.info("Event host-mic capture started")
        _, stderr = proc.communicate()
        stderr_text = (stderr or b"").decode("utf-8", errors="replace").strip()
        return int(proc.returncode or 0), stderr_text

    def _run_host_mic(self) -> None:
        try:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            returncode, stderr_text = self._spawn_and_wait_host_mic()
            configured_device = str(self.cfg.get("device", "")).strip()
            input_fmt = str(self.cfg.get("input_format", "alsa")).strip().lower() or "alsa"
            if (
                returncode not in (0, 255)
                and not self._stop.is_set()
                and sys.platform.startswith("linux")
                and input_fmt == "alsa"
                and not configured_device
            ):
                fallback_dev = _detect_default_linux_alsa_plughw()
                if fallback_dev:
                    LOG.info("Retrying Linux host-mic capture with fallback device %s", fallback_dev)
                    returncode, stderr_text = self._spawn_and_wait_host_mic(device_override=fallback_dev)
            if returncode not in (0, 255) and not self._stop.is_set():
                LOG.warning(
                    "Event host-mic capture exited with code %s: %s",
                    returncode,
                    stderr_text,
                )
        except Exception:
            if not self._stop.is_set():
                LOG.warning("Event host-mic capture failed", exc_info=True)
        finally:
            with self._proc_lock:
                self._proc = None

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
        with self._proc_lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b"q\n")
                    proc.stdin.flush()
            except OSError:
                pass
        if self._thread is not None:
            if self._use_host_mic():
                self._thread.join(timeout=max(timeout, 3.0))
                with self._proc_lock:
                    proc = self._proc
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    self._thread.join(timeout=2.0)
            else:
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
