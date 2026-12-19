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
        self._use_amp = self.device.startswith("cuda") and torch.cuda.is_available()
        self._amp_dtype = (
            torch.bfloat16
            if (self._use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )

    @torch.no_grad()
    def predict(self, image: Image.Image, prompts: list[str]) -> DetectionResult:
        return self.predict_batch([image], prompts)[0]

    @torch.no_grad()
    def _predict_batch_impl(self, images: list[Image.Image], prompts: list[str]) -> list[DetectionResult]:
        text_prompt = ". ".join(p.strip().lower() for p in prompts) + "."
        inputs = self.processor(
            images=images,
            text=[text_prompt] * len(images),
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        if self._use_amp:
            with torch.amp.autocast("cuda", dtype=self._amp_dtype):
                outputs = self.model(**inputs)
        else:
            outputs = self.model(**inputs)
        if hasattr(outputs, "logits") and outputs.logits is not None:
            outputs.logits = outputs.logits.float()
        if hasattr(outputs, "pred_boxes") and outputs.pred_boxes is not None:
            outputs.pred_boxes = outputs.pred_boxes.float()
        target_sizes = torch.tensor([[im.height, im.width] for im in images], device=self.device)
        processed_list = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.conf_threshold,
            text_threshold=self.conf_threshold,
            target_sizes=target_sizes,
        )

        results: list[DetectionResult] = []
        for processed in processed_list:
            kept_boxes: list[list[float]] = []
            kept_scores: list[float] = []
            kept_ids: list[int] = []
            raw_boxes = processed["boxes"].float().detach().cpu().numpy()
            raw_scores = processed["scores"].float().detach().cpu().numpy()
            raw_labels = processed.get("text_labels") or processed.get("labels") or []

            for box, score, label in zip(raw_boxes, raw_scores, raw_labels):
                cls_idx = _match_label_to_prompt_id(str(label), prompts)
                if cls_idx is None:
                    continue
                kept_boxes.append([float(v) for v in box])
                kept_scores.append(float(score))
                kept_ids.append(int(cls_idx))

            if not kept_boxes:
                results.append(
                    DetectionResult(
                        boxes=np.zeros((0, 4), dtype=np.float32),
                        scores=np.zeros((0,), dtype=np.float32),
                        class_ids=np.zeros((0,), dtype=np.int64),
                    )
                )
            else:
                results.append(
                    DetectionResult(
                        boxes=np.asarray(kept_boxes, dtype=np.float32),
                        scores=np.asarray(kept_scores, dtype=np.float32),
                        class_ids=np.asarray(kept_ids, dtype=np.int64),
                    )
                )
        return results

    @torch.no_grad()
    def predict_batch(self, images: list[Image.Image], prompts: list[str]) -> list[DetectionResult]:
        if not images:
            return []
        try:
            return self._predict_batch_impl(images, prompts)
        except RuntimeError:
            if len(images) == 1:
                raise
            if self._use_amp:
                torch.cuda.empty_cache()
            return [self._predict_batch_impl([im], prompts)[0] for im in images]
