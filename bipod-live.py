#!/usr/bin/env python3
"""Bipod Live v4.3 Audio - supervised multi-camera event recorder (unified backends).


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

import argparse
import faulthandler
import logging
import multiprocessing as mp
import os
import shutil  # noqa: F401 - kept at module level for test_rclone_uploads patching
import signal
import subprocess  # noqa: F401 - kept at module level for test_rclone_uploads patching
import sys
import threading

from modules.audio import (  # noqa: F401
    EventSidecarAudioCapture,
    PtsPlan,
    _ffmpeg_cfr_mode_args,
    _ffmpeg_cfr_mode_args_for_version,
    _new_audio_capture_temp_path,
    compute_audio_duration_plan,
    probe_duration_s,
    resolve_camera_audio_cfg,
)
from modules.capture import (  # noqa: F401
    FramePacket,
    HttpMjpegStream,
    camera_process,
    is_junk_frame,
)
from modules.config import (  # noqa: F401
    DEFAULT_FOLDER_ORDER,
    DEFAULT_TZ_POSIX,
    HEARTBEAT_SENTINEL,
    PERFORMANCE_SENTINEL,
    READY_SENTINEL,
    SCRIPT_DIR,
    TIMELAPSE_ROOT_NAME,
    VERSION,
    LocalTimeFormatter,
    _get_snapshot_cfg,
    _resolve_folder_order,
    _sanitise_label,
    apply_timezone,
    load_config,
    now_iso,
    now_iso_utc,
    resolve_log_path,
    resolve_path,
    safe_name,
    validate_config,
)
from modules.inference import (  # noqa: F401
    VALID_FRAME_MODES,
    StationaryFilter,
    _build_live_backend,
    _cached_class_tokens,
    _cached_policy_tokens,
    _filter_detections_by_policy,
    _make_tile_geometry,
    _normalize_class_tokens,
    _normalize_frame_mode,
    _parse_vulkan_gpu_index,
    _prepare_inference_batches,
    _resolve_target_infer_size,
    inference_process,
)
from modules.notifications import (  # noqa: F401
    CompositeNotifier,
    MeshCoreNotifier,
    MeshtasticNotifier,
    TrackNotifier,
    _mesh_allow_and_cooldown,
)
from modules.process import (  # noqa: F401
    _format_memory_mib,
    _ignore_worker_sigint,
    _isolate_process_group,
    _nvidia_memory_usage,
    _process_rss_bytes,
    close_mp_queue,
    force_kill_tree,
    put_latest,
    sd_notify,
    terminate_process,
)
from modules.recorder import (  # noqa: F401
    CLASS_PRIORITY,
    CameraRecorder,
    _build_event_paths,
    build_event_label,
)
from modules.storage import (  # noqa: F401
    AsyncJpegWriter,
    RcloneUploader,
    StorageManager,
    TrackCsvWriter,
    TrackLedger,
    TrackRecord,
    _cached_disk_usage,
    _crop_frame_with_padding,
    _submit_jpeg,
    _write_plain_jpeg_atomic,
)
from modules.supervisor import Supervisor  # noqa: F401
from modules.timelapse import TimelapseScheduler  # noqa: F401

_PERF_PATCHED_V4 = True
LOG = logging.getLogger("bipod")


def _apply_default_host_audio(cfg: dict) -> dict:
    """Resolve effective per-camera audio configs using host_audio fallback."""
    cameras = cfg.get("cameras")
    if not isinstance(cameras, dict):
        return cfg
    for cam_cfg in cameras.values():
        if not isinstance(cam_cfg, dict):
            continue
        resolved = resolve_camera_audio_cfg(cam_cfg, cfg)
        if resolved is not None:
            cam_cfg["audio"] = resolved
    return cfg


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
    _apply_default_host_audio(cfg)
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
