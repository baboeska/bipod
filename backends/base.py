from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import supervision as sv


@dataclass(frozen=True)
class DetectorInfo:
    """Read-only diagnostics for logs, status endpoints, and CLI probes."""

    backend: str
    model_path: str = ""
    input_size: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ImageDetector(ABC):
    """
    Base class for all Bipod image detection backends.
    """

    @abstractmethod
    def predict_bgr(
        self,
        img_bgr: np.ndarray,
        conf_thresh: float,
    ) -> sv.Detections:
        """
        Run inference on a BGR OpenCV image and return
        standardized Supervision detections.
        """
        raise NotImplementedError

    def info(self) -> DetectorInfo:
        """Optional runtime metadata for logging and /status endpoints."""
        size = getattr(self, "input_size", None)
        return DetectorInfo(
            backend=self.__class__.__name__,
            model_path=str(getattr(self, "model_path", "") or ""),
            input_size=int(size) if isinstance(size, (int, float)) else None,
        )

    def close(self) -> None:
        """
        Optional cleanup.
        RKNN and VIPLite/NBG use this.
        OpenVINO and RF-DETR can ignore it.
        """
        return None

    def __enter__(self) -> ImageDetector:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
