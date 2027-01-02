"""Storage, SQLite archive, track ledger, JPEG I/O, and rclone upload helpers."""
from __future__ import annotations

import csv
import logging
import os
import queue
import shutil
import sqlite3
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.config import _resolve_folder_order, now_iso, resolve_path
from modules.notifications import TrackNotifier

LOG = logging.getLogger("bipod")

_DISK_USAGE_CACHE: dict[str, tuple[float, object]] = {}
_DISK_USAGE_LOCK = threading.Lock()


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
