"""
Rockchip RKNN NPU + YOLO backend adapter for Bipod Image Sorter.

Design notes:
- Imports `rknnlite.api.RKNNLite` lazily inside `__init__` so non-RKNN hosts
  (x86/NVIDIA/OpenVINO) never fail at import time.
- Letterboxes BGR -> RGB frames to `(input_size, input_size)` and maps boxes
  back to the original unpadded image coordinates so downstream consumers
  receive consistent pixel boxes.
- Supports split `(1, 4, N)` + `(1, nc, N)` heads, YOLOv5, YOLO11 / end-to-end /
  raw outputs, and YOLO26 split-head output layouts.
- Implements `close()` to release the RKNN NPU runtime cleanly.
"""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from .base import ImageDetector

COCO_80_CLASSES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def letterbox_with_meta(
    img_bgr: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, float, float]:
    """
    Resize with aspect-ratio-preserving padding.

    Returns:
        (padded_img, scale_ratio, pad_left, pad_top)
    """
    h, w = img_bgr.shape[:2]
    target_h, target_w = new_shape
    ratio = min(target_h / max(1, h), target_w / max(1, w))
    nh = max(1, int(round(h * ratio)))
    nw = max(1, int(round(w * ratio)))

    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (target_h - nh) // 2
    bottom = target_h - nh - top
    left = (target_w - nw) // 2
    right = target_w - nw - left

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    return padded, ratio, float(left), float(top)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid for raw model logits."""
    clipped = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _peak_filter(scores: np.ndarray) -> np.ndarray:
    """8-neighbor local-maximum filter to suppress anchor halos on split heads."""
    h, w = scores.shape
    padded = np.pad(scores, 1, mode="constant", constant_values=-1.0)
    local_max = np.ones_like(scores, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbor = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            local_max &= scores >= neighbor
    return local_max


def _unletterbox_xyxy(
    boxes_xyxy: np.ndarray,
    ratio: float,
    pad_x: float,
    pad_y: float,
    orig_h: int,
    orig_w: int,
) -> np.ndarray:
    """Project `xyxy` boxes from letterboxed model space back to original image space."""
    if len(boxes_xyxy) == 0:
        return np.empty((0, 4), dtype=np.float32)

    out = boxes_xyxy.astype(np.float32).copy()
    safe_ratio = ratio if ratio > 0 else 1.0
    out[:, [0, 2]] = (out[:, [0, 2]] - pad_x) / safe_ratio
    out[:, [1, 3]] = (out[:, [1, 3]] - pad_y) / safe_ratio
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(max(0, orig_w)))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(max(0, orig_h)))
    return out


def _nms_xyxy(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    conf_thresh: float,
    nms_thresh: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run NMS on `xyxy` boxes in letterboxed image space."""
    if len(boxes_xyxy) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=int),
        )

    xywh_list = [
        [
            float(b[0]),
            float(b[1]),
            max(0.0, float(b[2] - b[0])),
            max(0.0, float(b[3] - b[1])),
        ]
        for b in boxes_xyxy
    ]
    indices = cv2.dnn.NMSBoxes(xywh_list, scores.tolist(), conf_thresh, nms_thresh)
    if len(indices) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=int),
        )

    keep = np.asarray(indices).flatten().astype(int)
    return (
        boxes_xyxy[keep].astype(np.float32),
        scores[keep].astype(np.float32),
        class_ids[keep].astype(int),
    )


class RknnYoloBackend(ImageDetector):
    """Runs YOLO object detection on Rockchip NPU hardware via `rknnlite.api.RKNNLite`."""

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        class_names: list[str] | None = None,
        nms_thresh: float = 0.45,
    ):
        from rknnlite.api import RKNNLite

        self.model_path = model_path
        self.input_size = int(input_size)
        self.class_names = (
            list(class_names) if class_names is not None else list(COCO_80_CLASSES)
        )
        self.nms_thresh = float(nms_thresh)
        self._rknn = RKNNLite()

        if self._rknn.load_rknn(model_path) != 0:
            raise RuntimeError(f"Could not load RKNN model: {model_path}")

        if self._rknn.init_runtime() != 0:
            try:
                self._rknn.release()
            except Exception:
                pass
            raise RuntimeError("RKNN NPU hardware initialization failed")

    def _names_for_ids(self, class_ids: np.ndarray) -> np.ndarray:
        """Convert integer class IDs into string labels for `detections.data['class_name']`."""
        num_classes = len(self.class_names)
        return np.array(
            [
                self.class_names[int(cid)]
                if 0 <= int(cid) < num_classes
                else str(int(cid))
                for cid in class_ids
            ],
            dtype=object,
        )

    def _empty_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=int),
        )

    def _decode_split_box_cls(
        self, outputs: list[np.ndarray], conf_thresh: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Decode split `(1, 4, N)` box + `(1, nc, N)` class tensors."""
        if len(outputs) != 2:
            return None

        num_classes = len(self.class_names)
        squeezed = [np.squeeze(np.asarray(o)) for o in outputs]
        box_idx = next(
            (i for i, arr in enumerate(squeezed) if arr.ndim == 2 and 4 in arr.shape and num_classes not in arr.shape),
            None,
        )
        cls_idx = next(
            (i for i, arr in enumerate(squeezed) if arr.ndim == 2 and num_classes in arr.shape),
            None,
        )
        if box_idx is None or cls_idx is None or box_idx == cls_idx:
            return None

        b = squeezed[box_idx]
        c = squeezed[cls_idx]
        if b.shape[0] == 4 and b.shape[1] != 4:
            b = b.T
        if c.shape[0] == num_classes and c.shape[1] != num_classes:
            c = c.T
        if b.shape[0] != c.shape[0] or c.shape[1] != num_classes:
            return None

        probs = _sigmoid(c) if (c.max() > 1.0 or c.min() < 0.0) else c
        class_ids = np.argmax(probs, axis=1)
        scores = probs[np.arange(len(probs)), class_ids]

        mask = scores >= conf_thresh
        if not np.any(mask):
            return self._empty_arrays()

        boxes_xywh = b[mask].astype(np.float32)
        if boxes_xywh.size > 0 and boxes_xywh.max() <= 1.5:
            boxes_xywh *= float(self.input_size)

        boxes_xyxy = np.stack(
            [
                boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5,
                boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5,
                boxes_xywh[:, 0] + boxes_xywh[:, 2] * 0.5,
                boxes_xywh[:, 1] + boxes_xywh[:, 3] * 0.5,
            ],
            axis=1,
        ).astype(np.float32)

        return _nms_xyxy(
            boxes_xyxy, scores[mask], class_ids[mask], conf_thresh, self.nms_thresh
        )
      
    def _decode_v26_split(
        self,
        outputs: list[np.ndarray],
        conf_thresh: float,
        lb_shape: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode YOLO26 split-head outputs.

        YOLO26 RKNN exports produce 6 tensors, ordered as:
            outputs[0] = (1, 4, 80, 80)  box head, stride  8
            outputs[1] = (1, 4, 40, 40)  box head, stride 16
            outputs[2] = (1, 4, 20, 20)  box head, stride 32
            outputs[3] = (1, C, 80, 80)  class head, stride  8
            outputs[4] = (1, C, 40, 40)  class head, stride 16
            outputs[5] = (1, C, 20, 20)  class head, stride 32

        Box channels are (left, top, right, bottom) distances in
        STRIDE units, relative to the anchor cell centre. Multiply
        by stride to get pixel distances.

        Class head contains raw logits; sigmoid is applied here.
        A peak filter reduces the per-object anchor halo to a
        small number of representative anchors before NMS.
        """
        if len(outputs) != 6:
            return self._empty_arrays()

        num_classes = len(self.class_names)
        lb_h, lb_w = lb_shape
        boxes_list, scores_list, cids_list = [], [], []

        # Process each of the three scales
        for i in range(3):
            box = np.squeeze(outputs[i])         # (4, H, W)
            cls = np.squeeze(outputs[i + 3])     # (C, H, W)

            # Guard against malformed outputs
            if box.ndim != 3 or box.shape[0] != 4:
                continue
            if cls.ndim != 3 or cls.shape[0] != num_classes:
                continue

            _, H, W = box.shape
            stride_y = lb_h / float(H)
            stride_x = lb_w / float(W)

            # Class head: raw logits -> sigmoid
            probs = _sigmoid(cls) if (cls.max() > 1.0 or cls.min() < 0.0) else cls

            # Per-anchor: max class score and its class
            max_scores = np.max(probs, axis=0)   # (H, W)
            class_ids = np.argmax(probs, axis=0) # (H, W)

            # Peak filter: keep only local maxima in the score map.
            # This turns a 5×5 anchor halo around one object into a
            # handful of representative anchors, drastically reducing
            # NMS workload and false positives.
            peak = _peak_filter(max_scores)
            ys, xs = np.where((max_scores >= conf_thresh) & peak)

            if len(ys) == 0:
                continue

            # Gather box channels for the surviving anchors: (N, 4)
            # Layout is (left, top, right, bottom) in stride units.
            ltrb = box[:, ys, xs].T.astype(np.float32)

            # Anchor centre in letterboxed pixel space
            gx = (xs.astype(np.float32) + 0.5) * stride_x
            gy = (ys.astype(np.float32) + 0.5) * stride_y

            # Convert ltrb distances to pixel-space xyxy
            x1 = gx - ltrb[:, 0] * stride_x
            y1 = gy - ltrb[:, 1] * stride_y
            x2 = gx + ltrb[:, 2] * stride_x
            y2 = gy + ltrb[:, 3] * stride_y

            boxes_list.append(
                np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
            )
            scores_list.append(max_scores[ys, xs].astype(np.float32))
            cids_list.append(class_ids[ys, xs].astype(int))

        if not boxes_list:
            return self._empty_arrays()

        return _nms_xyxy(
            np.vstack(boxes_list),
            np.concatenate(scores_list),
            np.concatenate(cids_list),
            conf_thresh,
            self.nms_thresh,
        )
    def _decode_v5(
        self, outputs: list[np.ndarray], conf_thresh: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode YOLOv5 4D grid outputs with objectness * class score filtering."""
        num_classes = len(self.class_names)
        boxes_list, scores_list, cids_list = [], [], []
        expected_c = (num_classes + 5) * 3

        for output in outputs:
            if output.ndim != 4 or output.shape[1] != expected_c:
                continue
            _, _, h, w = output.shape
            stride_c = num_classes + 5
            o = (
                output.reshape(1, 3, stride_c, h, w)
                .transpose(0, 1, 3, 4, 2)
                .reshape(-1, stride_c)
            )
            obj = _sigmoid(o[:, 4])
            mask = obj >= conf_thresh
            if not np.any(mask):
                continue

            rows = o[mask]
            obj_masked = obj[mask]
            cls_probs = _sigmoid(rows[:, 5:])
            cids = np.argmax(cls_probs, axis=1)
            confs = obj_masked * cls_probs[np.arange(len(rows)), cids]
            keep = confs >= conf_thresh
            if not np.any(keep):
                continue

            xywh = rows[keep, :4]
            x1 = xywh[:, 0] - xywh[:, 2] * 0.5
            y1 = xywh[:, 1] - xywh[:, 3] * 0.5
            x2 = xywh[:, 0] + xywh[:, 2] * 0.5
            y2 = xywh[:, 1] + xywh[:, 3] * 0.5

            boxes_list.append(np.stack([x1, y1, x2, y2], axis=1).astype(np.float32))
            scores_list.append(confs[keep].astype(np.float32))
            cids_list.append(cids[keep].astype(int))

        if not boxes_list:
            return self._empty_arrays()

        return _nms_xyxy(
            np.vstack(boxes_list),
            np.concatenate(scores_list),
            np.concatenate(cids_list),
            conf_thresh,
            self.nms_thresh,
        )

    def _decode_detections_2d(
        self, outputs: list[np.ndarray], conf_thresh: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode post-processed / end-to-end 2D/3D tensor layouts [N, >=6] or [1, N, >=6]."""
        num_classes = len(self.class_names)
        boxes_list, scores_list, cids_list = [], [], []

        for out in outputs:
            arr = np.asarray(out)
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim != 2 or not (6 <= arr.shape[1] <= 16):
                continue

            scores = arr[:, 4].astype(np.float32)
            keep = scores >= conf_thresh
            if not np.any(keep):
                continue

            sub = arr[keep]
            cids = np.rint(sub[:, 5]).astype(int)
            if num_classes > 0:
                valid = (cids >= 0) & (cids < num_classes)
                sub = sub[valid]
                cids = cids[valid]
                scores = scores[keep][valid]
            if len(sub) == 0:
                continue

            raw_boxes = sub[:, :4].astype(np.float32)
            cxcywh_mask = (raw_boxes[:, 2] <= raw_boxes[:, 0]) | (raw_boxes[:, 3] <= raw_boxes[:, 1])
            if np.any(cxcywh_mask):
                b = raw_boxes[cxcywh_mask]
                raw_boxes[cxcywh_mask, 0] = b[:, 0] - b[:, 2] * 0.5
                raw_boxes[cxcywh_mask, 1] = b[:, 1] - b[:, 3] * 0.5
                raw_boxes[cxcywh_mask, 2] = b[:, 0] + b[:, 2] * 0.5
                raw_boxes[cxcywh_mask, 3] = b[:, 1] + b[:, 3] * 0.5

            boxes_list.append(raw_boxes)
            scores_list.append(scores.astype(np.float32))
            cids_list.append(cids)

        if not boxes_list:
            return self._empty_arrays()

        return (
            np.vstack(boxes_list),
            np.concatenate(scores_list),
            np.concatenate(cids_list),
        )

    def predict_bgr(self, img_bgr: np.ndarray, conf_thresh: float = 0.25) -> sv.Detections:
        """Run detection on a BGR frame and return detections in original image coordinates."""
        if img_bgr is None or img_bgr.size == 0:
            return sv.Detections.empty()

        orig_h, orig_w = img_bgr.shape[:2]
        padded, ratio, pad_x, pad_y = letterbox_with_meta(
            img_bgr, new_shape=(self.input_size, self.input_size)
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        # RKNNLite with NHWC input expects [1, H, W, C]
        inp = np.expand_dims(rgb, axis=0)

        outputs = self._rknn.inference(inputs=[inp], data_format="nhwc")
        if not outputs:
            return sv.Detections.empty()

        split_res = self._decode_split_box_cls(outputs, conf_thresh)
        if split_res is not None:
            boxes, scores, cids = split_res
        else:
            boxes, scores, cids = self._decode_detections_2d(outputs, conf_thresh)
            if len(boxes) == 0:
                boxes, scores, cids = self._decode_v5(outputs, conf_thresh)
            if len(boxes) == 0:
                boxes, scores, cids = self._decode_v26_split(
                    outputs, conf_thresh, lb_shape=(self.input_size, self.input_size)
                )

        if len(boxes) == 0:
            return sv.Detections.empty()

        mapped_boxes = _unletterbox_xyxy(boxes, ratio, pad_x, pad_y, orig_h, orig_w)
        return sv.Detections(
            xyxy=mapped_boxes,
            confidence=scores.astype(np.float32),
            class_id=cids.astype(int),
            data={"class_name": self._names_for_ids(cids)},
        )

    def close(self) -> None:
        """Release RKNN runtime resources."""
        if getattr(self, "_rknn", None) is not None:
            try:
                self._rknn.release()
            except Exception:
                pass
            self._rknn = None
