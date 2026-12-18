"""Zero-cost no-reference image quality and shift feature extraction."""

import math

import numpy as np
import torch
import torch.nn.functional as F

QUALITY_FEATURE_NAMES = (
    "laplacian_var",
    "luminance_mean",
    "luminance_std",
    "dark_frac",
    "bright_frac",
    "highfreq_noise",
    "saturation_mean",
)


def extract_quality_features(image_tensor: torch.Tensor) -> np.ndarray:
    """Compute 7 no-reference quality statistics on CHW or BCHW [0, 1] RGB tensor.

    Returns float32 numpy array of shape (7,) for CHW input or (B, 7) for BCHW input.
    """
    single = image_tensor.ndim == 3
    if single:
        x = image_tensor.unsqueeze(0)
    elif image_tensor.ndim == 4:
        x = image_tensor
    else:
        raise ValueError(f"Expected 3D CHW or 4D BCHW tensor, got shape {tuple(image_tensor.shape)}")

    x = x.detach().float().clamp(0.0, 1.0)
    b, c, _, _ = x.shape
    if c == 3:
        weights = torch.tensor([0.299, 0.587, 0.114], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
        y = (x * weights).sum(dim=1, keepdim=True)
        max_c = x.max(dim=1, keepdim=True).values
        min_c = x.min(dim=1, keepdim=True).values
        sat = ((max_c - min_c) / (max_c + 1e-6)).mean(dim=(1, 2, 3))
    else:
        y = x.mean(dim=1, keepdim=True)
        sat = torch.zeros(b, dtype=x.dtype, device=x.device)

    lap_kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)
    lap = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), lap_kernel)
    lap_var = torch.log(lap.var(dim=(1, 2, 3), unbiased=False) + 1e-8)

    lum_mean = y.mean(dim=(1, 2, 3))
    lum_std = y.std(dim=(1, 2, 3), unbiased=False)
    dark_frac = (y < 0.1).float().mean(dim=(1, 2, 3))
    bright_frac = (y > 0.9).float().mean(dim=(1, 2, 3))

    # Immerkaer (1996) 3x3 high-pass noise estimator via MAD.
    noise_kernel = torch.tensor(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)
    hp = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), noise_kernel).abs()
    hp_flat = hp.view(b, -1)
    mad = hp_flat.median(dim=1).values
    highfreq_noise = mad * math.sqrt(math.pi / 2.0) / 6.0

    feats = torch.stack(
        [lap_var, lum_mean, lum_std, dark_frac, bright_frac, highfreq_noise, sat],
        dim=1,
    )
    out = feats.cpu().numpy().astype(np.float32)
    return out[0] if single else out
