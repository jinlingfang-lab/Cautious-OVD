"""Closed-set YOLO11 anchor baseline mapped into canonical traffic classes."""

import numpy as np
from PIL import Image

from src.detectors.base import BaseDetector, DetectionResult


class YOLOClosedDetector(BaseDetector):
    """Wraps ultralytics.YOLO and maps COCO traffic classes to canonical IDs."""

    def __init__(
        self,
        weights: str = "yolo11s.pt",
        device: str = "cuda",
        conf_threshold: float = 0.01,
        coco_to_canonical: dict[str, str] | None = None,
        canonical_to_id: dict[str, int] | None = None,
    ):
        from ultralytics import YOLO

        self.name = weights.replace(".pt", "")
        self.device = device
        self.conf_threshold = conf_threshold
        self.coco_to_canonical = coco_to_canonical or {}
        self.canonical_to_id = canonical_to_id or {}
        self.model = YOLO(weights)

    def predict(self, image: Image.Image, prompts: list[str]) -> DetectionResult:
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
        names = results[0].names
        raw_boxes = results[0].boxes.xyxy.detach().cpu().numpy()
        raw_scores = results[0].boxes.conf.detach().cpu().numpy()
        raw_cls = results[0].boxes.cls.detach().cpu().numpy().astype(int)

        kept_boxes: list[list[float]] = []
        kept_scores: list[float] = []
        kept_ids: list[int] = []
        for box, score, cid in zip(raw_boxes, raw_scores, raw_cls):
            coco_name = str(names.get(int(cid), "")).lower()
            canonical = self.coco_to_canonical.get(coco_name)
            if canonical and canonical in self.canonical_to_id:
                kept_boxes.append([float(v) for v in box])
                kept_scores.append(float(score))
                kept_ids.append(int(self.canonical_to_id[canonical]))

        if not kept_boxes:
            return DetectionResult(
                boxes=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                class_ids=np.zeros((0,), dtype=np.int64),
            )
        return DetectionResult(
            boxes=np.asarray(kept_boxes, dtype=np.float32),
            scores=np.asarray(kept_scores, dtype=np.float32),
            class_ids=np.asarray(kept_ids, dtype=np.int64),
        )
