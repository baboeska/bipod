"""Inference worker, tiling, batch preparation, stationary vehicle filter, and policy filtering."""
from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.config import (
    HEARTBEAT_SENTINEL,
    PERFORMANCE_SENTINEL,
    READY_SENTINEL,
    LocalTimeFormatter,
)
from modules.process import _ignore_worker_sigint, put_latest

LOG = logging.getLogger("bipod")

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
