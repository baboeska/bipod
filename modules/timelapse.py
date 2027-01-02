"""Periodic plain-JPEG timelapse scheduler with disk safety checks."""
from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from modules.capture import FramePacket
from modules.config import TIMELAPSE_ROOT_NAME, safe_name
from modules.storage import AsyncJpegWriter, RcloneUploader, _cached_disk_usage, _submit_jpeg

LOG = logging.getLogger("bipod")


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
