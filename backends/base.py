from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import supervision as sv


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
        pass

    def close(self):
        """
        Optional cleanup.
        RKNN uses this.
        OpenVINO and RF-DETR can ignore it.
        """
        pass