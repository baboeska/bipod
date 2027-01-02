"""Event-gated sidecar audio capture and FFmpeg duration/CFR helpers."""
from __future__ import annotations

import functools as _functools
import json as _json
import logging
import math as _math
import os
import re
import subprocess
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
