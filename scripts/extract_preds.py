"""Offline single-pass prediction, quality-feature, and matching cache extractor.

Runs a frozen detector once on a dataset split (optionally under a synthetic
high-resolution corruption and/or across 3 prompt templates), and stores
predictions, GT matches, and 7D image-quality statistics into .jsonl.gz or .parquet.
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.corruptions import CORRUPTIONS, corrupt
from src.data.bdd100k import parse_bdd100k_labels, resolve_bdd_paths
from src.data.dawn import parse_dawn_dataset
from src.data.schema import ImageRecord, load_prompt_config
from src.data.splits import build_bdd_splits
from src.detectors import build_detector
from src.matching import box_iou, match_image_detections
from src.quality import extract_quality_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract offline OVD prediction cache.")
    parser.add_argument(
        "--detector",
        choices=["yolo-world-s", "yolo-world-l", "grounding-dino-t", "yolo11s"],
        required=True,
    )
    parser.add_argument("--dataset", choices=["bdd100k", "dawn"], required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument(
        "--split",
        choices=[
            "cal_clean",
            "test_id_clear_day",
            "test_shift_night",
            "test_shift_rain",
            "test_shift_fog_snow",
            "all_dawn",
        ],
        default="test_id_clear_day",
    )
    parser.add_argument("--prompt-config", type=str, default="configs/prompts.json")
    parser.add_argument("--prompt-set", choices=["canonical", "synonym", "descriptive"], default="canonical")
    parser.add_argument("--prompt-ensemble", action="store_true", help="Run all 3 prompt sets for M5 consistency.")
    parser.add_argument("--corruption", choices=list(CORRUPTIONS.keys()), default=None)
    parser.add_argument("--severity", type=int, default=0)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--conf-threshold", type=float, default=0.01)
    parser.add_argument("--cal-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="Inference batch size (default: 8 for grounding-dino-t, 1 otherwise).")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out", type=str, required=True)
    return parser.parse_args()


def _load_records(args: argparse.Namespace, cfg: dict) -> list[ImageRecord]:
    data_root = Path(args.data_dir)
    class_to_id = cfg["class_to_id"]
    if args.dataset == "dawn":
        return parse_dawn_dataset(data_root, class_to_id)

    train_json, train_img_dir = resolve_bdd_paths(data_root, "train")
    val_json, val_img_dir = resolve_bdd_paths(data_root, "val")
    if val_json is None or val_img_dir is None:
        raise FileNotFoundError(f"Could not locate BDD100K val labels/images under {data_root}")
    train_recs = (
        parse_bdd100k_labels(train_json, train_img_dir, class_to_id)
        if train_json is not None and train_img_dir is not None
        else []
    )
    val_recs = parse_bdd100k_labels(val_json, val_img_dir, class_to_id)
    splits = build_bdd_splits(train_recs, val_recs, cal_size=args.cal_size, seed=args.seed)
    return splits[args.split]


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _tensor_to_pil(x: torch.Tensor) -> Image.Image:
    arr = (x.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def _prompt_consistency(primary, alt_results: list) -> tuple[np.ndarray, np.ndarray]:
    n = len(primary.boxes)
    if n == 0 or not alt_results:
        return np.zeros(n, dtype=np.float32), np.ones(n, dtype=np.float32)
    score_matrix = [primary.scores.astype(np.float32)]
    agree_counts = np.ones(n, dtype=np.float32)
    for alt in alt_results:
        alt_scores = np.zeros(n, dtype=np.float32)
        if len(alt.boxes) > 0:
            ious = box_iou(primary.boxes, alt.boxes)
            for i in range(n):
                cls_mask = alt.class_ids == primary.class_ids[i]
                if not np.any(cls_mask):
                    continue
                valid_ious = np.where(cls_mask, ious[i], -1.0)
                best_j = int(np.argmax(valid_ious))
                if valid_ious[best_j] >= 0.5:
                    alt_scores[i] = float(alt.scores[best_j])
                    agree_counts[i] += 1.0
        score_matrix.append(alt_scores)
    stacked = np.stack(score_matrix, axis=1)
    return stacked.std(axis=1).astype(np.float32), (agree_counts / float(1 + len(alt_results))).astype(np.float32)


def _write_cache(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pylist(rows)
        pq.write_table(table, out_path)
        return

    with gzip.open(out_path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _load_image_for_record(
    rec: ImageRecord, idx: int, corruption: str | None, severity: int, seed: int
) -> tuple[Image.Image, torch.Tensor]:
    with Image.open(rec.path) as raw_im:
        rgb_im = raw_im.convert("RGB")
    tensor_chw = _pil_to_tensor(rgb_im)
    if corruption and severity > 0:
        tensor_chw = corrupt(tensor_chw.unsqueeze(0), corruption, severity, seed=seed + idx)[0]
        rgb_im = _tensor_to_pil(tensor_chw)
    return rgb_im, tensor_chw


def main() -> None:
    args = parse_args()
    cfg = load_prompt_config(args.prompt_config)
    records = _load_records(args, cfg)
    if args.max_images is not None:
        records = records[: args.max_images]

    detector = build_detector(
        args.detector,
        device=args.device,
        conf_threshold=args.conf_threshold,
        coco_to_canonical=cfg["coco_to_canonical"],
        canonical_to_id=cfg["class_to_id"],
    )
    primary_prompts = cfg["prompt_sets"][args.prompt_set]
    use_ensemble = bool(args.prompt_ensemble and args.detector != "yolo11s")
    alt_prompt_sets = (
        [prompts for name, prompts in cfg["prompt_sets"].items() if name != args.prompt_set]
        if use_ensemble
        else []
    )

    batch_size = args.batch_size if args.batch_size is not None else (8 if args.detector == "grounding-dino-t" else 1)
    batch_size = max(1, int(batch_size))

    # Outer loop over prompt sets ensures set_classes() runs once per template, not per image.
    qualities: list[list[float]] = []
    img_sizes: list[tuple[int, int]] = []
    primary_results = []
    with tqdm(total=len(records), desc=f"extract {args.detector} [{args.split}] bs={batch_size}") as pbar:
        for start in range(0, len(records), batch_size):
            batch_recs = records[start : start + batch_size]
            batch_imgs = []
            for offset, rec in enumerate(batch_recs):
                rgb_im, tensor_chw = _load_image_for_record(
                    rec, start + offset, args.corruption, args.severity, args.seed
                )
                qualities.append(extract_quality_features(tensor_chw).tolist())
                img_sizes.append((rgb_im.width, rgb_im.height))
                batch_imgs.append(rgb_im)
            primary_results.extend(detector.predict_batch(batch_imgs, primary_prompts))
            pbar.update(len(batch_recs))

    alt_results_per_set = []
    for alt_idx, alt_prompts in enumerate(alt_prompt_sets, start=1):
        per_img = []
        with tqdm(
            total=len(records),
            desc=f"prompt-ens {alt_idx}/{len(alt_prompt_sets)} [{args.split}] bs={batch_size}",
        ) as pbar:
            for start in range(0, len(records), batch_size):
                batch_recs = records[start : start + batch_size]
                batch_imgs = [
                    _load_image_for_record(
                        rec, start + offset, args.corruption, args.severity, args.seed
                    )[0]
                    for offset, rec in enumerate(batch_recs)
                ]
                per_img.extend(detector.predict_batch(batch_imgs, alt_prompts))
                pbar.update(len(batch_recs))
        alt_results_per_set.append(per_img)

    rows: list[dict] = []
    for idx, rec in enumerate(records):
        primary = primary_results[idx]
        alt_results = [alt_set[idx] for alt_set in alt_results_per_set]
        p_std, p_agree = _prompt_consistency(primary, alt_results)
        w, h = img_sizes[idx]

        gt_boxes = np.asarray(rec.boxes, dtype=np.float32).reshape(-1, 4)
        gt_classes = np.asarray(rec.class_ids, dtype=np.int64).reshape(-1)
        matched = match_image_detections(
            primary.boxes,
            primary.scores,
            primary.class_ids,
            gt_boxes,
            gt_classes,
            image_wh=(w, h),
            iou_threshold=args.iou_threshold,
        )

        rows.append(
            {
                "image_id": rec.image_id,
                "dataset": rec.dataset,
                "weather": rec.weather,
                "timeofday": rec.timeofday,
                "width": int(w),
                "height": int(h),
                "quality": qualities[idx],
                "boxes": primary.boxes.tolist(),
                "scores": primary.scores.tolist(),
                "class_ids": primary.class_ids.tolist(),
                "is_tp": matched["is_tp"].tolist(),
                "matched_iou": matched["matched_iou"].tolist(),
                "scale_bucket": matched["scale_bucket"].tolist(),
                "norm_area": matched["norm_area"].tolist(),
                "aspect_ratio": matched["aspect_ratio"].tolist(),
                "center_dist": matched["center_dist"].tolist(),
                "prompt_score_std": p_std.tolist(),
                "prompt_iou_agree": p_agree.tolist(),
                "gt_classes": gt_classes.tolist(),
                "gt_matched_scores": matched["gt_matched_scores"].tolist(),
                "gt_matched_pred_idx": matched["gt_matched_pred_idx"].tolist(),
            }
        )

    out_path = Path(args.out)
    _write_cache(rows, out_path)
    print(f"Saved {len(rows)} image caches to {out_path}")


if __name__ == "__main__":
    main()
