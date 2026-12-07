#!/usr/bin/env python3
"""
Unified Bipod Video Event Extractor (`bipod_video.py`)

Extracts per-track object events and highest-confidence snapshots from videos across:
  - rtx  : NVIDIA TensorRT + RF-DETR
  - ov   : OpenVINO + YOLO (CPU / GPU / NPU / AUTO)
  - rknn : Rockchip RKNN NPU + YOLO models
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

import av
import cv2
import supervision as sv
from tqdm import tqdm

# --- DEFAULT CONFIGURATION ---
DEFAULT_BACKEND = "auto"
DEFAULT_SOURCE = "~/Videos"
DEFAULT_OUTPUT = "~/Video_Events"
DEFAULT_CONF = 0.40
DEFAULT_SAMPLE_SEC = 1.0
DEFAULT_MODE = "auto"
DEFAULT_TILE_THRESHOLD = 1000
DEFAULT_TILE_SIZE = 640
DEFAULT_TILE_OVERLAP = 100
DEFAULT_MAX_EDGE = 1920
DEFAULT_DEVICE = "AUTO"

MAX_TRACKS_PER_VIDEO = 500
MAX_SNAPSHOTS_PER_VIDEO = 200

PRIORITY: list[str] = [
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
    "train",
    "boat",
    # Livestock and animals
    "cow",
    "sheep",
    "horse",
    "bird",
    "dog",
    "cat",
]
PRIORITY_RANK: dict[str, int] = {name: idx for idx, name in enumerate(PRIORITY)}
ALLOWED_CLASSES: set[str] = set(PRIORITY)

VIDEO_EXTENSIONS: set[str] = {
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".flv",
    ".mjpg",
}


# --- CLI ---

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bipod-video",
        description="Unified video event extractor for RTX (RF-DETR), OpenVINO (YOLO), and RKNN (YOLO).",
    )
    parser.add_argument(
        "--backend",
        "-b",
        choices=["auto", "rtx", "ov", "rknn"],
        default=DEFAULT_BACKEND,
        help=f"inference backend: auto, rtx, ov, or rknn (default: {DEFAULT_BACKEND})",
    )
    parser.add_argument(
        "--input",
        "-i",
        default=DEFAULT_SOURCE,
        help=f"source directory to scan for videos (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=DEFAULT_OUTPUT,
        help=f"output directory for CSVs and snapshots (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--model",
        "-m",
        required=True,
        help="path to model file or OpenVINO model directory",
    )
    parser.add_argument(
        "--conf",
        "-c",
        type=float,
        default=DEFAULT_CONF,
        help=f"detection confidence threshold between 0.0 and 1.0 (default: {DEFAULT_CONF})",
    )
    parser.add_argument(
        "--sample-sec",
        type=float,
        default=DEFAULT_SAMPLE_SEC,
        help=f"approximate interval in seconds between sampled frames (default: {DEFAULT_SAMPLE_SEC})",
    )
    parser.add_argument(
        "--mode",
        choices=["resize", "tile", "auto"],
        default=DEFAULT_MODE,
        help=(
            "resize: full-frame; tile: always tile; "
            f"auto: tile frames with long edge >= --tile-threshold (default: {DEFAULT_MODE})"
        ),
    )
    parser.add_argument(
        "--tile-threshold",
        type=int,
        default=DEFAULT_TILE_THRESHOLD,
        help=f"long-edge threshold for tiling in auto mode (default: {DEFAULT_TILE_THRESHOLD})",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=DEFAULT_TILE_SIZE,
        help=f"tile width/height in pixels (default: {DEFAULT_TILE_SIZE})",
    )
    parser.add_argument(
        "--tile-overlap",
        type=int,
        default=DEFAULT_TILE_OVERLAP,
        help=f"overlap between adjacent tiles in pixels (default: {DEFAULT_TILE_OVERLAP})",
    )
    parser.add_argument(
        "--max-edge",
        type=int,
        default=DEFAULT_MAX_EDGE,
        help=f"downscale frames larger than this before inference (default: {DEFAULT_MAX_EDGE})",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help=f"device selector for OpenVINO backend, e.g. AUTO, CPU, GPU, GPU.1, NPU (default: {DEFAULT_DEVICE})",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print per-frame detection and tracker debug info",
    )
    return parser.parse_args()


# --- BACKEND AUTODETECTION & FACTORY ---

def _has_module(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False


def _is_openvino_model(path: str) -> bool:
    p = Path(path)
    if p.is_dir():
        return any(p.glob("*.xml"))
    return p.suffix.lower() in {".xml", ".onnx"}


def resolve_backend(requested: str, model_path: str) -> str:
    if requested != "auto":
        return requested

    ext = Path(model_path).suffix.lower()
    if ext == ".rknn":
        return "rknn"
    if _is_openvino_model(model_path):
        return "ov"
    if ext in {".trt", ".engine"}:
        return "rtx"

    if _has_module("rknnlite.api"):
        return "rknn"
    if _has_module("rfdetr"):
        return "rtx"
    if _has_module("ultralytics") or _has_module("openvino"):
        return "ov"

    raise RuntimeError(
        f"Could not autodetect backend for model '{model_path}'. "
        "Specify --backend {rtx,ov,rknn} explicitly."
    )


def build_backend(backend_name: str, args: argparse.Namespace, model_path: str):
    if backend_name == "rtx":
        from backends.rtx_rfdetr import RtxRfdetrBackend

        return RtxRfdetrBackend(model_path=model_path)

    if backend_name == "ov":
        from backends.ov_yolo import OvYoloBackend

        return OvYoloBackend(model_path=model_path, device=args.device)

    if backend_name == "rknn":
        from backends.rknn_yolo import RknnYoloBackend

        return RknnYoloBackend(model_path=model_path, input_size=args.tile_size)

    raise ValueError(f"Unsupported backend: {backend_name}")


# --- HELPERS ---

def pick_primary(detected_classes: set[str]) -> str:
    if not detected_classes:
        return "empty_or_unknown"
    return min(
        detected_classes,
        key=lambda name: (PRIORITY_RANK.get(name, len(PRIORITY_RANK)), name),
    )


def is_within(path: str, parent: str) -> bool:
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def unique_video_prefix(video_rel: str) -> str:
    rel = Path(video_rel)
    readable = "_".join(rel.with_suffix("").parts)
    readable = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in readable)
    digest = hashlib.sha1(str(rel).encode("utf-8")).hexdigest()[:10]
    return f"{readable}_{digest}"


def log_failure(log_path: str, video_rel: str, reason: str) -> None:
    p = Path(log_path)
    is_new = not p.exists() or p.stat().st_size == 0
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["timestamp", "video_file", "reason"])
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            str(video_rel),
            reason,
        ])


def open_compatible_csv(output_dir: str, filename: str, fieldnames: list[str]):
    path = os.path.join(output_dir, filename)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "r", newline="", encoding="utf-8") as f:
            existing_header = next(csv.reader(f), [])
        if existing_header != fieldnames:
            stem, ext = os.path.splitext(filename)
            path = os.path.join(output_dir, f"{stem}_unified{ext}")
            if os.path.exists(path) and os.path.getsize(path) > 0:
                with open(path, "r", newline="", encoding="utf-8") as f:
                    alt_header = next(csv.reader(f), [])
                if alt_header != fieldnames:
                    raise ValueError(
                        f"{path} exists with an incompatible header. "
                        "Rename it or choose another output directory."
                    )

    file_exists = os.path.exists(path) and os.path.getsize(path) > 0
    handle = open(path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    if not file_exists:
        writer.writeheader()
    return handle, writer, path


def prepare_and_detect_frame(
    img_bgr,
    detector,
    slicer: sv.InferenceSlicer,
    conf_thresh: float,
    mode: str,
    max_edge: int,
    tile_threshold: int,
) -> tuple[sv.Detections, object]:
    h, w = img_bgr.shape[:2]
    long_edge = max(h, w)
    proc_img = img_bgr

    if long_edge > max_edge:
        scale = max_edge / long_edge
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        proc_img = cv2.resize(img_bgr, new_size, interpolation=cv2.INTER_AREA)
        long_edge = max(proc_img.shape[:2])

    use_tiles = mode == "tile" or (mode == "auto" and long_edge >= tile_threshold)
    detections = slicer(proc_img) if use_tiles else detector.predict_bgr(proc_img, conf_thresh)
    return detections, proc_img


def create_tracker(sampled_fps: float, conf_thresh: float):
    if _has_module("trackers"):
        from trackers import ByteTrackTracker

        return ByteTrackTracker(
            frame_rate=sampled_fps,
            track_activation_threshold=conf_thresh,
            minimum_consecutive_frames=1,
            minimum_iou_threshold=0.3,
            lost_track_buffer=max(30, int(round(sampled_fps * 10))),
        )

    return sv.ByteTrack(
        frame_rate=max(1, int(round(sampled_fps))),
        lost_track_buffer=max(30, int(round(sampled_fps * 10))),
        track_activation_threshold=conf_thresh,
        minimum_matching_threshold=0.5,
        minimum_consecutive_frames=1,
    )


def update_tracker(tracker, detections: sv.Detections) -> sv.Detections:
    if hasattr(tracker, "update_with_detections"):
        return tracker.update_with_detections(detections)
    return tracker.update(detections)


def resolve_detection_class(cls_idx: int, detections: sv.Detections, idx: int) -> str | None:
    data = getattr(detections, "data", None) or {}
    if "class_name" in data and data["class_name"] is not None and idx < len(data["class_name"]):
        return str(data["class_name"][idx])

    try:
        from rfdetr.assets.coco_classes import COCO_CLASSES

        mapped = COCO_CLASSES.get(cls_idx)
        if mapped is not None:
            return str(mapped)
    except Exception:
        pass

    return str(cls_idx)


# --- VIDEO PROCESSING ---

def process_video(
    video_path: str,
    video_rel: str,
    args: argparse.Namespace,
    snapshot_dir: str,
    detector,
    slicer: sv.InferenceSlicer,
):
    events: list[dict] = []
    video_prefix = unique_video_prefix(video_rel)
    active_tracks: dict[int, dict] = {}
    snapshot_count = 0
    snapshot_limit_reached = False

    with av.open(video_path) as container:
        if not container.streams.video:
            raise ValueError("No video stream found")

        stream = container.streams.video[0]
        if stream.average_rate is None:
            raise ValueError("Could not determine average frame rate")

        native_fps = float(stream.average_rate)
        if native_fps <= 0:
            raise ValueError(f"Invalid video frame rate: {native_fps}")

        frames_to_skip = max(1, round(native_fps * args.sample_sec))
        sampled_fps = native_fps / frames_to_skip
        tracker = create_tracker(sampled_fps=sampled_fps, conf_thresh=args.conf)

        frame_idx = 0
        try:
            for frame in container.decode(video=0):
                if frame_idx % frames_to_skip != 0:
                    frame_idx += 1
                    continue

                img_bgr = frame.to_ndarray(format="bgr24")
                timestamp_sec = (
                    float(frame.time)
                    if frame.time is not None
                    else frame_idx / native_fps
                )

                detections, proc_img = prepare_and_detect_frame(
                    img_bgr=img_bgr,
                    detector=detector,
                    slicer=slicer,
                    conf_thresh=args.conf,
                    mode=args.mode,
                    max_edge=args.max_edge,
                    tile_threshold=args.tile_threshold,
                )

                if args.debug:
                    print(f"\n[{video_rel} @ {timestamp_sec:.2f}s] raw dets={len(detections)}")

                tracked = update_tracker(tracker, detections)

                if (
                    tracked is None
                    or len(tracked) == 0
                    or tracked.tracker_id is None
                    or tracked.class_id is None
                    or tracked.confidence is None
                ):
                    frame_idx += 1
                    continue

                for det_i, (xyxy, conf, cls_id, track_id) in enumerate(
                    zip(tracked.xyxy, tracked.confidence, tracked.class_id, tracked.tracker_id)
                ):
                    if track_id is None:
                        continue

                    track_id_int = int(track_id)
                    cls_idx = int(cls_id)
                    class_name = resolve_detection_class(cls_idx, tracked, det_i)
                    if class_name is None or class_name not in ALLOWED_CLASSES:
                        continue

                    conf_float = float(conf)
                    is_new_track = track_id_int not in active_tracks
                    is_new_peak = False
                    old_snapshot_file = ""

                    if is_new_track:
                        if len(active_tracks) >= MAX_TRACKS_PER_VIDEO:
                            continue
                        active_tracks[track_id_int] = {
                            "class_name": class_name,
                            "start_time": timestamp_sec,
                            "last_seen": timestamp_sec,
                            "peak_conf": conf_float,
                            "snapshot_file": "",
                        }
                        is_new_peak = True
                    else:
                        track = active_tracks[track_id_int]
                        track["last_seen"] = timestamp_sec
                        if conf_float > track["peak_conf"]:
                            track["peak_conf"] = conf_float
                            if track["class_name"] != class_name:
                                old_snapshot_file = track["snapshot_file"]
                                track["class_name"] = class_name
                            is_new_peak = True

                    if not is_new_peak:
                        continue

                    x1, y1, x2, y2 = map(int, xyxy)
                    pad_x = max(0, int((x2 - x1) * 0.1))
                    pad_y = max(0, int((y2 - y1) * 0.1))
                    cx1 = max(0, x1 - pad_x)
                    cy1 = max(0, y1 - pad_y)
                    cx2 = min(proc_img.shape[1], x2 + pad_x)
                    cy2 = min(proc_img.shape[0], y2 + pad_y)

                    if cx2 <= cx1 or cy2 <= cy1:
                        continue

                    crop = proc_img[cy1:cy2, cx1:cx2]
                    if crop.size == 0:
                        continue

                    track = active_tracks[track_id_int]
                    has_snapshot = bool(track["snapshot_file"])
                    if not has_snapshot and snapshot_count >= MAX_SNAPSHOTS_PER_VIDEO:
                        if not snapshot_limit_reached:
                            print(
                                f"\n[warn] {video_rel}: snapshot limit "
                                f"({MAX_SNAPSHOTS_PER_VIDEO}) reached",
                                file=sys.stderr,
                            )
                            snapshot_limit_reached = True
                        continue

                    snap_name = f"{video_prefix}_track{track_id_int}_{track['class_name']}.jpg"
                    snap_path = os.path.join(snapshot_dir, snap_name)

                    if cv2.imwrite(snap_path, crop):
                        if old_snapshot_file and old_snapshot_file != snap_name:
                            old_path = os.path.join(snapshot_dir, old_snapshot_file)
                            if os.path.exists(old_path):
                                try:
                                    os.remove(old_path)
                                except OSError:
                                    pass
                        track["snapshot_file"] = snap_name
                        if not has_snapshot:
                            snapshot_count += 1

                frame_idx += 1

        except Exception as exc:
            raise ValueError(f"Error during frame decoding or inference: {exc}") from exc

    class_counts = Counter(track["class_name"] for track in active_tracks.values())
    primary_class = pick_primary(set(class_counts))

    for track_id_int, track in active_tracks.items():
        duration = max(0.0, track["last_seen"] - track["start_time"])
        events.append({
            "video_file": video_rel,
            "video_primary_class": primary_class,
            "class_name": track["class_name"],
            "start_time_sec": round(track["start_time"], 2),
            "end_time_sec": round(track["last_seen"], 2),
            "duration_sec": round(duration, 2),
            "peak_confidence": round(track["peak_conf"], 2),
            "track_id": track_id_int,
            "snapshot_file": track["snapshot_file"],
        })

    summary = {
        "video_file": video_rel,
        "primary_class": primary_class,
        "total_unique_objects": len(active_tracks),
        "class_counts": dict(class_counts),
    }

    return events, summary


# --- MAIN ---

def main() -> int:
    args = parse_args()

    if args.sample_sec <= 0:
        print("Error: --sample-sec must be greater than zero.", file=sys.stderr)
        return 2
    if not 0.0 <= args.conf <= 1.0:
        print("Error: --conf must be between 0.0 and 1.0.", file=sys.stderr)
        return 2
    if args.max_edge <= 0 or args.tile_size <= 0 or args.tile_threshold <= 0:
        print("Error: --max-edge, --tile-size, and --tile-threshold must be positive.", file=sys.stderr)
        return 2
    if not 0 <= args.tile_overlap < args.tile_size:
        print("Error: --tile-overlap must be >= 0 and smaller than --tile-size.", file=sys.stderr)
        return 2

    source_dir = os.path.abspath(os.path.expandvars(os.path.expanduser(args.input)))
    output_root = os.path.abspath(os.path.expandvars(os.path.expanduser(args.output)))
    model_path = os.path.abspath(os.path.expandvars(os.path.expanduser(args.model)))

    if is_within(output_root, source_dir):
        print("Error: output directory cannot be inside the input directory.", file=sys.stderr)
        return 2
    if not os.path.isdir(source_dir):
        print(f"Error: source directory does not exist: {source_dir}", file=sys.stderr)
        return 2
    if not os.path.exists(model_path):
        print(f"Error: model path not found: {model_path}", file=sys.stderr)
        return 1

    try:
        backend_name = resolve_backend(args.backend, model_path)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"--> Selected backend '{backend_name}' (requested: '{args.backend}') "
        f"with model: {model_path}"
    )

    try:
        detector = build_backend(backend_name, args, model_path)
    except Exception as exc:
        print(f"Error: could not initialize '{backend_name}' backend: {exc}", file=sys.stderr)
        return 1

    slicer = sv.InferenceSlicer(
        callback=lambda tile_bgr: detector.predict_bgr(tile_bgr, args.conf),
        slice_wh=(args.tile_size, args.tile_size),
        overlap_wh=(args.tile_overlap, args.tile_overlap),
        overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION,
    )

    os.makedirs(output_root, exist_ok=True)
    snapshot_dir = os.path.join(output_root, "snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)

    event_fields = [
        "video_file",
        "video_primary_class",
        "class_name",
        "start_time_sec",
        "end_time_sec",
        "duration_sec",
        "peak_confidence",
        "track_id",
        "snapshot_file",
    ]
    summary_fields = [
        "video_file",
        "primary_class",
        "total_unique_objects",
        "class_counts",
    ]
    csv_err = os.path.join(output_root, "failures.csv")

    csv_file = None
    summary_file = None
    cumulative_counts = Counter()

    try:
        print(f"--> Scanning for videos in {source_dir}...")
        all_videos: list[str] = []
        for root, dirs, files in os.walk(source_dir):
            dirs[:] = [
                d for d in dirs if not is_within(os.path.join(root, d), output_root)
            ]
            for filename in files:
                if Path(filename).suffix.lower() in VIDEO_EXTENSIONS:
                    all_videos.append(os.path.join(root, filename))

        all_videos.sort()
        print(
            f"--> Found {len(all_videos)} videos. "
            f"Backend: {backend_name}, Mode: {args.mode}, Sample: {args.sample_sec}s"
        )

        csv_file, writer, csv_out = open_compatible_csv(output_root, "events.csv", event_fields)
        summary_file, summary_writer, csv_sum = open_compatible_csv(
            output_root, "video_summary.csv", summary_fields
        )

        pbar = tqdm(all_videos, desc=f"Processing Videos ({backend_name})", unit="vid")
        for vid_path in pbar:
            video_rel = os.path.relpath(vid_path, source_dir)
            try:
                events, summary = process_video(
                    video_path=vid_path,
                    video_rel=video_rel,
                    args=args,
                    snapshot_dir=snapshot_dir,
                    detector=detector,
                    slicer=slicer,
                )

                for event in events:
                    writer.writerow(event)
                csv_file.flush()

                summary_writer.writerow({
                    "video_file": summary["video_file"],
                    "primary_class": summary["primary_class"],
                    "total_unique_objects": summary["total_unique_objects"],
                    "class_counts": json.dumps(summary["class_counts"], sort_keys=True),
                })
                summary_file.flush()

                cumulative_counts.update(summary["class_counts"])
                running_total = sum(cumulative_counts.values())
                running_text = ", ".join(
                    f"{name}:{count}" for name, count in cumulative_counts.most_common()
                )
                pbar.set_postfix_str(
                    f"video={summary['primary_class']} "
                    f"({summary['total_unique_objects']}) | "
                    f"total={running_total} | {running_text}"
                )

            except Exception as exc:
                print(f"\n[skip] {video_rel}: {exc}", file=sys.stderr)
                try:
                    log_failure(csv_err, video_rel, str(exc))
                except Exception as log_exc:
                    print(f"[error] Could not write failure log: {log_exc}", file=sys.stderr)

        print(f"\nAll done! Events saved to: {csv_out}")
        print(f"Video summaries saved to: {csv_sum}")
        print(f"Snapshots saved to: {snapshot_dir}")
        return 0

    finally:
        if csv_file is not None:
            csv_file.close()
        if summary_file is not None:
            summary_file.close()
        detector.close()


if __name__ == "__main__":
    sys.exit(main())