"""High-resolution synthetic camera and driving-scene corruptions on [0, 1] tensors.

Upgrades the 32x32 corruption primitives from cautious-vision so kernel sizes
scale proportionally with min(H, W), making them realistic on 720p/1080p frames
while staying fast and valid on smaller unit-test tensors.
"""

import math

import torch
import torch.nn.functional as F


def _check_severity(severity: int) -> int:
    if severity not in (1, 2, 3, 4, 5):
        raise ValueError(f"severity must be in 1..5, got {severity}")
    return severity


def _scale_factor(x: torch.Tensor, ref_dim: int = 720) -> float:
    _, _, h, w = x.shape
    return max(0.15, float(min(h, w)) / float(ref_dim))


def gaussian_noise(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    sd = (0.02, 0.04, 0.06, 0.08, 0.10)[severity - 1]
    noise = torch.randn(x.shape, dtype=x.dtype, generator=generator).to(x.device) * sd
    return (x + noise).clamp(0.0, 1.0)


def defocus_blur(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    base_sigma = (1.0, 1.8, 2.6, 3.5, 4.5)[severity - 1]
    sigma = max(0.5, base_sigma * _scale_factor(x))
    ksize = 2 * math.ceil(2.0 * sigma) + 1
    ksize = max(3, min(ksize, min(x.shape[-2], x.shape[-1]) | 1))
    coords = torch.arange(ksize, dtype=x.dtype, device=x.device) - (ksize - 1) / 2.0
    weights = torch.exp(-(coords**2) / (2.0 * sigma**2))
    weights = weights / weights.sum()
    kernel = torch.outer(weights, weights).view(1, 1, ksize, ksize).repeat(3, 1, 1, 1)
    pad = ksize // 2
    padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    return F.conv2d(padded, kernel, groups=3).clamp(0.0, 1.0)


def motion_blur(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    base_len = (7, 13, 19, 27, 35)[severity - 1]
    length = max(3, int(round(base_len * _scale_factor(x))))
    if length % 2 == 0:
        length += 1
    kernel = torch.full(
        (1, 1, 1, length), 1.0 / length, dtype=x.dtype, device=x.device
    ).repeat(3, 1, 1, 1)
    pad = length // 2
    padded = F.pad(x, (pad, pad, 0, 0), mode="replicate")
    return F.conv2d(padded, kernel, groups=3).clamp(0.0, 1.0)


def low_light(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    factor = (0.70, 0.55, 0.40, 0.30, 0.20)[severity - 1]
    noise_sd = 0.008 * severity
    noise = torch.randn(x.shape, dtype=x.dtype, generator=generator).to(x.device) * noise_sd
    return (x * factor + noise).clamp(0.0, 1.0)


def fog(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    alpha = (0.20, 0.32, 0.44, 0.56, 0.68)[severity - 1]
    b, _, h, w = x.shape
    low = torch.rand((b, 1, 6, 6), dtype=x.dtype, generator=generator).to(x.device)
    field = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)
    t = alpha * (0.65 + 0.35 * field)
    return (x * (1.0 - t) + t * 0.82).clamp(0.0, 1.0)


def rain(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    prob = 0.0025 * severity
    b, _, h, w = x.shape
    seeds = (
        torch.rand((b, 1, h, w), dtype=x.dtype, generator=generator) < prob
    ).to(dtype=x.dtype, device=x.device)
    streak_len = max(5, min(21, int(round(17 * _scale_factor(x)))))
    if streak_len % 2 == 0:
        streak_len += 1
    kernel = torch.zeros((1, 1, streak_len, streak_len), dtype=x.dtype, device=x.device)
    center = streak_len // 2
    for row in range(streak_len):
        col = min(streak_len - 1, max(0, center + (row - center) // 3))
        kernel[0, 0, row, col] = 1.0
    pad = streak_len // 2
    streaks = F.conv2d(seeds, kernel, padding=pad).clamp(0.0, 1.0)
    return (x * 0.92 + 0.55 * streaks).clamp(0.0, 1.0)


CORRUPTIONS = {
    "gaussian_noise": gaussian_noise,
    "defocus_blur": defocus_blur,
    "motion_blur": motion_blur,
    "low_light": low_light,
    "fog": fog,
    "rain": rain,
}


def corrupt(
    x: torch.Tensor, name: str, severity: int, seed: int = 0
) -> torch.Tensor:
    """Apply named corruption at severity 1..5 using an isolated CPU Generator."""
    if name not in CORRUPTIONS:
        raise ValueError(f"unknown corruption: {name}")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return CORRUPTIONS[name](x, severity, generator)
