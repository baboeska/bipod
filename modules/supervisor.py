"""Main supervisor orchestrating camera workers, shared inference, recording, and health."""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue
import subprocess
import threading
import time
from typing import Any

import cv2
import numpy as np
import psutil

from modules.capture import FramePacket, camera_process
from modules.config import (
    HEARTBEAT_SENTINEL,
    PERFORMANCE_SENTINEL,
    READY_SENTINEL,
    _resolve_folder_order,
    resolve_path,
    safe_name,
)
from modules.inference import inference_process
from modules.notifications import CompositeNotifier, MeshCoreNotifier, MeshtasticNotifier
from modules.process import (
    _format_memory_mib,
    _nvidia_memory_usage,
    _process_rss_bytes,
    close_mp_queue,
    put_latest,
    sd_notify,
    terminate_process,
)
from modules.recorder import CameraRecorder
from modules.storage import AsyncJpegWriter, RcloneUploader, StorageManager, TrackCsvWriter, TrackLedger
from modules.timelapse import TimelapseScheduler

LOG = logging.getLogger("bipod")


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
