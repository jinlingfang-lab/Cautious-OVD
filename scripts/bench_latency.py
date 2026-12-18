"""Measure local per-image overhead of quality extraction + M4 calibration + CRC gating."""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.calibration import ScaleQualityCalibrator
from src.quality import extract_quality_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark post-hoc edge calibration latency.")
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--boxes-per-image", type=int, default=20)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = (
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )

    rng = np.random.default_rng(42)
    n_fit = 500
    fit_records = {
        "scores": rng.uniform(0.05, 0.95, size=n_fit),
        "norm_area": rng.uniform(1e-4, 0.1, size=n_fit),
        "aspect_ratio": rng.uniform(0.4, 2.5, size=n_fit),
        "center_dist": rng.uniform(0.0, 0.7, size=n_fit),
        "quality": rng.normal(size=(n_fit, 7)),
        "is_tp": rng.integers(0, 2, size=n_fit),
    }
    cal = ScaleQualityCalibrator().fit(fit_records)

    images = [
        torch.rand((3, args.height, args.width), dtype=torch.float32, device=device)
        for _ in range(min(8, args.num_images))
    ]
    sample_boxes = {
        "scores": rng.uniform(0.05, 0.95, size=args.boxes_per_image),
        "norm_area": rng.uniform(1e-4, 0.1, size=args.boxes_per_image),
        "aspect_ratio": rng.uniform(0.4, 2.5, size=args.boxes_per_image),
        "center_dist": rng.uniform(0.0, 0.7, size=args.boxes_per_image),
    }

    # Warm-up
    _ = extract_quality_features(images[0])
    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for i in range(args.num_images):
        q = extract_quality_features(images[i % len(images)])
        rec = dict(sample_boxes)
        rec["quality"] = np.repeat(q[None, :], args.boxes_per_image, axis=0)
        probs = cal.predict(rec)
        _ = probs >= 0.35
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_img_ms = elapsed_ms / float(args.num_images)
    print(
        f"device={device} resolution={args.width}x{args.height} "
        f"images={args.num_images} total_ms={elapsed_ms:.2f} overhead_ms_per_image={per_img_ms:.3f}"
    )


if __name__ == "__main__":
    main()
