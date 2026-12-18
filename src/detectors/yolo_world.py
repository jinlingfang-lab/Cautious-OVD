"""YOLO-World v2 open-vocabulary detector wrapper (lazy ultralytics import)."""

import numpy as np
from PIL import Image

from src.detectors.base import BaseDetector, DetectionResult


class YOLOWorldDetector(BaseDetector):
    """Wraps ultralytics.YOLOWorld with prompt caching."""

    def __init__(self, weights: str = "yolov8s-worldv2.pt", device: str = "cuda", conf_threshold: float = 0.01):
        from ultralytics import YOLOWorld

        self.name = weights.replace(".pt", "")
        self.device = device
        self.conf_threshold = conf_threshold
        self.model = YOLOWorld(weights)
        self._active_prompts: tuple[str, ...] | None = None

    def predict(self, image: Image.Image, prompts: list[str]) -> DetectionResult:
        prompt_tuple = tuple(prompts)
        if self._active_prompts != prompt_tuple:
            self.model.set_classes(list(prompts))
            self._active_prompts = prompt_tuple

        results = self.model.predict(
            image,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return DetectionResult(
                boxes=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                class_ids=np.zeros((0,), dtype=np.int64),
            )
        boxes = results[0].boxes
        return DetectionResult(
            boxes=boxes.xyxy.detach().cpu().numpy().astype(np.float32),
            scores=boxes.conf.detach().cpu().numpy().astype(np.float32),
            class_ids=boxes.cls.detach().cpu().numpy().astype(np.int64),
        )
