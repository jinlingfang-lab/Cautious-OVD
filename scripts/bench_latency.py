"""Measure local per-image overhead of quality extraction + M6 calibration + CRC gating.

Note: Measures deployed M6 calibrator with optional real cache box densities and
calibrated CRC threshold; excludes offline transductive C3 domain density-ratio fitting.
"""

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.calibration import ClassScaleQualityPromptCalibrator
from src.conformal import SplitConformalRiskController, filter_detectable_gt
from src.data.splits import split_calibration_rows
from src.quality import extract_quality_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark post-hoc M6 calibration + CRC gating latency.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Optional detector cache dir with cal_clean.jsonl.gz.")
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--boxes-per-image", type=int, default=20)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def _load_real_samples(cache_dir: Path, num_images: int, alpha: float):
    with gzip.open(cache_dir / "cal_clean.jsonl.gz", "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    cal_fit, cal_crc = split_calibration_rows(rows, fit_fraction=0.5, seed=42)

    fields = [
        "scores",
        "class_ids",
        "is_tp",
        "norm_area",
        "aspect_ratio",
        "center_dist",
        "prompt_score_std",
        "prompt_iou_agree",
    ]
    fit_chunks = {k: [] for k in fields}
    q_chunks = []
    for r in cal_fit:
        n = len(r["scores"])
        if n == 0:
            continue
        for k in fields:
            fit_chunks[k].append(np.asarray(r[k]))
        q_chunks.append(np.repeat(np.asarray(r["quality"], dtype=np.float32)[None, :], n, axis=0))
    fit_flat = {k: np.concatenate(v, axis=0) for k, v in fit_chunks.items()}
    fit_flat["quality"] = np.vstack(q_chunks)
    cal = ClassScaleQualityPromptCalibrator().fit(fit_flat)

    # Fit CRC threshold on disjoint cal_crc
    crc_gt = []
    sample_dicts = []
    for r in cal_crc:
        n = len(r["scores"])
        if n == 0:
            continue
        rec = {k: np.asarray(r[k]) for k in fields if k != "is_tp"}
        rec["quality"] = np.repeat(np.asarray(r["quality"], dtype=np.float32)[None, :], n, axis=0)
        sample_dicts.append(rec)
        probs = cal.predict(rec)
        gt_idx = np.asarray(r["gt_matched_pred_idx"], dtype=np.int32)
        valid = gt_idx >= 0
        if np.any(valid):
            crc_gt.append(probs[gt_idx[valid]])
    tau = SplitConformalRiskController(alpha=alpha).fit(filter_detectable_gt(crc_gt, True)).threshold
    chosen = [sample_dicts[i % len(sample_dicts)] for i in range(num_images)]
    mean_boxes = float(np.mean([len(d["scores"]) for d in chosen]))
    return cal, chosen, float(tau), mean_boxes


def _build_synthetic_samples(num_images: int, boxes_per_image: int):
    rng = np.random.default_rng(42)
    n_fit = 500
    fit_records = {
        "scores": rng.uniform(0.05, 0.95, size=n_fit),
        "class_ids": rng.integers(0, 10, size=n_fit),
        "norm_area": rng.uniform(1e-4, 0.1, size=n_fit),
        "aspect_ratio": rng.uniform(0.4, 2.5, size=n_fit),
        "center_dist": rng.uniform(0.0, 0.7, size=n_fit),
        "prompt_score_std": rng.uniform(0.01, 0.15, size=n_fit),
        "prompt_iou_agree": rng.uniform(0.4, 1.0, size=n_fit),
        "quality": rng.normal(size=(n_fit, 7)),
        "is_tp": rng.integers(0, 2, size=n_fit),
    }
    cal = ClassScaleQualityPromptCalibrator().fit(fit_records)
    base = {
        "scores": rng.uniform(0.05, 0.95, size=boxes_per_image),
        "class_ids": rng.integers(0, 10, size=boxes_per_image),
        "norm_area": rng.uniform(1e-4, 0.1, size=boxes_per_image),
        "aspect_ratio": rng.uniform(0.4, 2.5, size=boxes_per_image),
        "center_dist": rng.uniform(0.0, 0.7, size=boxes_per_image),
        "prompt_score_std": rng.uniform(0.01, 0.15, size=boxes_per_image),
        "prompt_iou_agree": rng.uniform(0.4, 1.0, size=boxes_per_image),
    }
    return cal, [dict(base) for _ in range(num_images)], 0.25, float(boxes_per_image)


def main() -> None:
    args = parse_args()
    device = (
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    if args.cache_dir:
        cal, samples, tau, mean_boxes = _load_real_samples(Path(args.cache_dir), args.num_images, args.alpha)
        src_label = Path(args.cache_dir).name
    else:
        cal, samples, tau, mean_boxes = _build_synthetic_samples(args.num_images, args.boxes_per_image)
        src_label = "synthetic"

    images = [
        torch.rand((3, args.height, args.width), dtype=torch.float32, device=device)
        for _ in range(min(8, args.num_images))
    ]
    _ = extract_quality_features(images[0])
    if device == "cuda":
        torch.cuda.synchronize()

    q_ms = 0.0
    cal_ms = 0.0
    gate_ms = 0.0
    for i in range(args.num_images):
        rec = dict(samples[i])
        n_b = len(rec["scores"])

        t0 = time.perf_counter()
        q = extract_quality_features(images[i % len(images)])
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        rec["quality"] = np.repeat(q[None, :], n_b, axis=0)
        probs = cal.predict(rec)
        t2 = time.perf_counter()

        _ = probs >= tau
        t3 = time.perf_counter()

        q_ms += (t1 - t0) * 1000.0
        cal_ms += (t2 - t1) * 1000.0
        gate_ms += (t3 - t2) * 1000.0

    n = float(args.num_images)
    total_ms = q_ms + cal_ms + gate_ms
    print(
        f"source={src_label} device={device} resolution={args.width}x{args.height} "
        f"mean_boxes={mean_boxes:.1f} tau={tau:.3f} "
        f"quality_ms={q_ms/n:.3f} m6_cal_ms={cal_ms/n:.3f} gate_ms={gate_ms/n:.4f} "
        f"total_ms={total_ms/n:.3f} (excludes offline transductive C3 batch fitting)"
    )


if __name__ == "__main__":
    main()
