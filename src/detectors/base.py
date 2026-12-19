"""Abstract detector interface and normalized output container."""

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class DetectionResult:
    """Normalized xyxy detections for a single image."""

    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray


class BaseDetector:
    """Unified zero-shot / closed-set detector wrapper."""

    name: str = "base"

    def predict(self, image: Image.Image, prompts: list[str]) -> DetectionResult:
        raise NotImplementedError

    def predict_batch(self, images: list[Image.Image], prompts: list[str]) -> list[DetectionResult]:
        return [self.predict(image, prompts) for image in images]
