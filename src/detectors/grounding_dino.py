"""Grounding DINO (Swin-T) open-vocabulary detector wrapper (lazy transformers import)."""

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms

from src.detectors.base import BaseDetector, DetectionResult

_STOPWORDS = frozenset({"a", "an", "the", "on", "in", "at", "of", "or", "with", "for", "and", "to"})


def build_prompt_positive_map(
    text_prompt: str,
    prompts: list[str],
    input_ids: list[int],
    offsets: list[tuple[int, int]] | None = None,
    tokens: list[str] | None = None,
    special_ids: set[int] | None = None,
    dot_token_id: int | None = None,
) -> np.ndarray:
    """Build (num_prompts, seq_len) span weight matrix mapping text tokens to prompt IDs."""
    num_prompts = len(prompts)
    seq_len = len(input_ids)
    pos_map = np.zeros((num_prompts, seq_len), dtype=np.float32)
    if num_prompts == 0 or seq_len == 0:
        return pos_map

    special = special_ids or set()
    if offsets is not None and len(offsets) == seq_len:
        cursor = 0
        for p_idx, prompt in enumerate(prompts):
            norm_p = prompt.strip().lower()
            start = text_prompt.find(norm_p, cursor)
            if start < 0:
                start = text_prompt.find(norm_p)
            if start < 0:
                continue
            end = start + len(norm_p)
            cursor = end

            matched_all: list[int] = []
            matched_content: list[int] = []
            for t_idx, (t_start, t_end) in enumerate(offsets):
                if int(input_ids[t_idx]) in special or t_start >= t_end:
                    continue
                if t_start < end and t_end > start:
                    matched_all.append(t_idx)
                    sub = text_prompt[t_start:t_end].strip().lower()
                    if sub and sub not in _STOPWORDS:
                        matched_content.append(t_idx)
            chosen = matched_content if matched_content else matched_all
            if chosen:
                pos_map[p_idx, chosen] = 1.0 / float(len(chosen))
        if np.all(pos_map.sum(axis=1) > 0):
            return pos_map

    # Fallback: split token sequence cleanly on period tokens.
    pos_map.fill(0.0)
    dot_id = dot_token_id
    if dot_id is None and tokens is not None and "." in tokens:
        dot_id = int(input_ids[tokens.index(".")])
    spans: list[list[int]] = []
    current: list[int] = []
    for t_idx, tid in enumerate(input_ids):
        tid_int = int(tid)
        if tid_int in special:
            continue
        if dot_id is not None and tid_int == dot_id:
            if current:
                spans.append(current)
                current = []
        else:
            current.append(t_idx)
    if current:
        spans.append(current)
    for p_idx in range(min(num_prompts, len(spans))):
        toks = spans[p_idx]
        if toks:
            pos_map[p_idx, toks] = 1.0 / float(len(toks))
    return pos_map


class GroundingDINODetector(BaseDetector):
    """Wraps Hugging Face Grounding DINO Swin-T zero-shot detector."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        device: str = "cuda",
        conf_threshold: float = 0.05,
        nms_iou: float = 0.70,
        max_det: int = 300,
    ):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.name = "grounding-dino-t"
        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.conf_threshold = conf_threshold
        self.nms_iou = nms_iou
        self.max_det = max_det
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self._use_amp = self.device.startswith("cuda") and torch.cuda.is_available()
        self._amp_dtype = (
            torch.bfloat16
            if (self._use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self._pos_map_cache: dict[tuple[str, ...], torch.Tensor] = {}

    def _get_positive_map(
        self, text_prompt: str, prompts: list[str], sample_ids: torch.Tensor, target_len: int
    ) -> torch.Tensor:
        prompt_key = tuple(p.strip().lower() for p in prompts)
        seq_len = int(sample_ids.shape[0])
        cache_key = (prompt_key, seq_len, target_len)
        cached = self._pos_map_cache.get(cache_key)
        if cached is not None:
            return cached

        tok = self.processor.tokenizer
        offsets = None
        if getattr(tok, "is_fast", False):
            encoded = tok(text_prompt, return_offsets_mapping=True, add_special_tokens=True)
            if len(encoded["input_ids"]) == seq_len:
                offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
        special_ids = set(getattr(tok, "all_special_ids", []) or [])
        dot_id = tok.convert_tokens_to_ids(".")
        pos_np = build_prompt_positive_map(
            text_prompt=text_prompt,
            prompts=prompts,
            input_ids=sample_ids.detach().cpu().tolist(),
            offsets=offsets,
            special_ids=special_ids,
            dot_token_id=dot_id if isinstance(dot_id, int) else None,
        )
        if pos_np.shape[1] < target_len:
            padded = np.zeros((pos_np.shape[0], target_len), dtype=np.float32)
            padded[:, : pos_np.shape[1]] = pos_np
            pos_np = padded
        elif pos_np.shape[1] > target_len:
            pos_np = pos_np[:, :target_len]
        pos_t = torch.from_numpy(pos_np).to(self.device)
        self._pos_map_cache[cache_key] = pos_t
        return pos_t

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

        logits = outputs.logits.float()
        pred_boxes = outputs.pred_boxes.float()
        positive_map = self._get_positive_map(
            text_prompt, prompts, inputs.input_ids[0], target_len=int(logits.shape[-1])
        )
        probs = torch.sigmoid(logits)
        # (B, 900, K): mean probability across each prompt's token span
        class_scores = torch.matmul(probs, positive_map.T)

        results: list[DetectionResult] = []
        for b_idx, im in enumerate(images):
            w_img, h_img = float(im.width), float(im.height)
            cx, cy, bw, bh = pred_boxes[b_idx].unbind(-1)
            boxes_xyxy = torch.stack(
                [
                    (cx - 0.5 * bw).clamp(0.0, 1.0) * w_img,
                    (cy - 0.5 * bh).clamp(0.0, 1.0) * h_img,
                    (cx + 0.5 * bw).clamp(0.0, 1.0) * w_img,
                    (cy + 0.5 * bh).clamp(0.0, 1.0) * h_img,
                ],
                dim=-1,
            )

            sc_mat = class_scores[b_idx]  # (900, K)
            q_idx, cls_idx = torch.where(sc_mat >= self.conf_threshold)
            if len(q_idx) == 0:
                results.append(
                    DetectionResult(
                        boxes=np.zeros((0, 4), dtype=np.float32),
                        scores=np.zeros((0,), dtype=np.float32),
                        class_ids=np.zeros((0,), dtype=np.int64),
                    )
                )
                continue

            cand_scores = sc_mat[q_idx, cls_idx]
            cand_boxes = boxes_xyxy[q_idx]
            cand_cls = cls_idx

            # Pre-cap before NMS for speed if extremely permissive threshold is passed.
            pre_cap = max(self.max_det * 4, 1000)
            if len(cand_scores) > pre_cap:
                top_val, top_i = torch.topk(cand_scores, pre_cap)
                cand_scores = top_val
                cand_boxes = cand_boxes[top_i]
                cand_cls = cand_cls[top_i]

            keep = batched_nms(cand_boxes, cand_scores, cand_cls, self.nms_iou)[: self.max_det]
            results.append(
                DetectionResult(
                    boxes=cand_boxes[keep].detach().cpu().numpy().astype(np.float32),
                    scores=cand_scores[keep].detach().cpu().numpy().astype(np.float32),
                    class_ids=cand_cls[keep].detach().cpu().numpy().astype(np.int64),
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
