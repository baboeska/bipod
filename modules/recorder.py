"""Per-camera event ring buffer, MP4 writer, audio muxing, and peak-track snapshots."""
from __future__ import annotations

import logging
import math as _math
import os
import shutil
import subprocess
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from modules.audio import (
    EventSidecarAudioCapture,
    PtsPlan,
    _ffmpeg_cfr_mode_args,
    _new_audio_capture_temp_path,
    compute_audio_duration_plan,
    probe_duration_s,
    resolve_camera_audio_cfg,
)
from modules.capture import FramePacket
from modules.config import (
    _get_snapshot_cfg,
    _resolve_folder_order,
    _sanitise_label,
    now_iso,
    safe_name,
)
from modules.storage import (
    AsyncJpegWriter,
    RcloneUploader,
    StorageManager,
    TrackLedger,
    _cached_disk_usage,
    _crop_frame_with_padding,
    _submit_jpeg,
)

LOG = logging.getLogger("bipod")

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
            resolve_camera_audio_cfg(cam_cfg, cfg)
            if isinstance(cam_cfg, dict)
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
        has_audio_source = bool(
            self.audio_cfg
            and (
                str(self.audio_cfg.get("url") or "").strip()
                or str(self.audio_cfg.get("source") or "").strip().lower() in ("host_mic", "local", "mic")
                or str(self.audio_cfg.get("device") or "").strip()
            )
        )
        if self.audio_cfg and self.audio_cfg.get("enabled") and has_audio_source and self.tmp is not None:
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
