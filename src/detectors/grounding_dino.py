"""Grounding DINO (Swin-T) open-vocabulary detector wrapper (lazy transformers import)."""

import numpy as np
import torch
from PIL import Image

from src.detectors.base import BaseDetector, DetectionResult


def _match_label_to_prompt_id(label: str, prompts: list[str]) -> int | None:
    norm = label.strip().lower()
    if not norm:
        return None
    for idx, prompt in enumerate(prompts):
        p_norm = prompt.strip().lower()
        if norm == p_norm:
            return idx
    for idx, prompt in enumerate(prompts):
        p_norm = prompt.strip().lower()
        if norm in p_norm or p_norm in norm:
            return idx
    return None


class GroundingDINODetector(BaseDetector):
    """Wraps Hugging Face Grounding DINO Swin-T zero-shot detector."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        device: str = "cuda",
        conf_threshold: float = 0.05,
    ):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.name = "grounding-dino-t"
        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.conf_threshold = conf_threshold
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, image: Image.Image, prompts: list[str]) -> DetectionResult:
        text_prompt = ". ".join(p.strip().lower() for p in prompts) + "."
        inputs = self.processor(images=image, text=text_prompt, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        target_sizes = torch.tensor([[image.height, image.width]], device=self.device)
        processed = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.conf_threshold,
            text_threshold=self.conf_threshold,
            target_sizes=target_sizes,
        )[0]

        kept_boxes: list[list[float]] = []
        kept_scores: list[float] = []
        kept_ids: list[int] = []
        raw_boxes = processed["boxes"].detach().cpu().numpy()
        raw_scores = processed["scores"].detach().cpu().numpy()
        raw_labels = processed.get("text_labels") or processed.get("labels") or []

        for box, score, label in zip(raw_boxes, raw_scores, raw_labels):
            cls_idx = _match_label_to_prompt_id(str(label), prompts)
            if cls_idx is None:
                continue
            kept_boxes.append([float(v) for v in box])
            kept_scores.append(float(score))
            kept_ids.append(int(cls_idx))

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
