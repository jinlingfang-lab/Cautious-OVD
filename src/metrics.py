"""Detection calibration, failure-detection, mAP, and bootstrap confidence metrics."""

import math

import numpy as np


def detection_ece(conf: np.ndarray, is_tp: np.ndarray, bins: int = 10) -> float:
    """1D Detection Expected Calibration Error across confidence bins (default 10)."""
    c = np.asarray(conf, dtype=np.float64).reshape(-1)
    y = np.asarray(is_tp, dtype=np.float64).reshape(-1)
    if len(c) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = float(len(c))
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (c >= lo) & (c <= hi) if i == 0 else (c > lo) & (c <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(c[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def scale_2d_detection_ece(
    conf: np.ndarray,
    scale_buckets: np.ndarray,
    is_tp: np.ndarray,
    conf_bins: int = 10,
    num_scale_bins: int = 3,
) -> float:
    """2D Detection-ECE jointly partitioned by confidence bin and target scale bucket."""
    c = np.asarray(conf, dtype=np.float64).reshape(-1)
    s = np.asarray(scale_buckets, dtype=np.int64).reshape(-1)
    y = np.asarray(is_tp, dtype=np.float64).reshape(-1)
    if len(c) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, conf_bins + 1)
    ece = 0.0
    n = float(len(c))
    for sb in range(num_scale_bins):
        s_mask = s == sb
        if not np.any(s_mask):
            continue
        for i in range(conf_bins):
            lo, hi = edges[i], edges[i + 1]
            c_mask = (c >= lo) & (c <= hi) if i == 0 else (c > lo) & (c <= hi)
            mask = s_mask & c_mask
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            ece += (cnt / n) * abs(float(c[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def brier_score(conf: np.ndarray, is_tp: np.ndarray) -> float:
    """Mean squared error between predicted confidence and binary TP indicator."""
    c = np.asarray(conf, dtype=np.float64).reshape(-1)
    y = np.asarray(is_tp, dtype=np.float64).reshape(-1)
    if len(c) == 0:
        return float("nan")
    return float(np.mean((c - y) ** 2))


def binary_nll(conf: np.ndarray, is_tp: np.ndarray, eps: float = 1e-6) -> float:
    """Binary cross-entropy (negative log-likelihood) on TP/FP detection labels."""
    c = np.clip(np.asarray(conf, dtype=np.float64).reshape(-1), eps, 1.0 - eps)
    y = np.asarray(is_tp, dtype=np.float64).reshape(-1)
    if len(c) == 0:
        return float("nan")
    return float(-np.mean(y * np.log(c) + (1.0 - y) * np.log(1.0 - c)))


def failure_auroc(conf: np.ndarray, is_tp: np.ndarray) -> float:
    """TP-vs-FP ranking AUROC using tie-averaged ranks.

    Note: strictly monotonic 1D rescalings (e.g., M0 -> M1 global Platt) leave
    ranking AUROC unchanged; it measures discrimination rather than calibration.
    """
    c = np.asarray(conf, dtype=np.float64).reshape(-1)
    pos = np.asarray(is_tp, dtype=np.float64).reshape(-1) > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(c, kind="mergesort")
    sorted_c = c[order]
    sorted_pos = pos[order]

    ranks = np.empty(len(sorted_c), dtype=np.float64)
    i = 0
    while i < len(sorted_c):
        j = i + 1
        while j < len(sorted_c) and sorted_c[j] == sorted_c[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    sum_pos_ranks = float(ranks[sorted_pos].sum())
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def detection_aurc(conf: np.ndarray, is_tp: np.ndarray) -> float:
    """Area under the selective FP-risk vs detection-coverage curve (lower is better)."""
    c = np.asarray(conf, dtype=np.float64).reshape(-1)
    y = np.asarray(is_tp, dtype=np.float64).reshape(-1)
    if len(c) == 0:
        return float("nan")
    order = np.argsort(-c, kind="mergesort")
    errors = 1.0 - y[order]
    k = np.arange(1, len(errors) + 1, dtype=np.float64)
    risk_k = np.cumsum(errors) / k
    return float(risk_k.mean())


def compute_ap(scores: np.ndarray, is_tp: np.ndarray, num_gt: int) -> float:
    """Compute 101-point COCO-interpolated Average Precision for a single class."""
    if num_gt <= 0:
        return float("nan")
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    tp = np.asarray(is_tp, dtype=np.float64).reshape(-1)
    if len(s) == 0:
        return 0.0

    order = np.argsort(-s, kind="mergesort")
    tp_sorted = tp[order]
    fp_sorted = 1.0 - tp_sorted

    tp_cum = np.cumsum(tp_sorted)
    fp_cum = np.cumsum(fp_sorted)
    recalls = tp_cum / float(num_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for idx in range(len(mpre) - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])

    recall_grid = np.linspace(0.0, 1.0, 101)
    ap_vals = []
    for r in recall_grid:
        valid = mpre[mrec >= r]
        ap_vals.append(float(valid.max()) if len(valid) > 0 else 0.0)
    return float(np.mean(ap_vals))


def compute_map(per_class: dict[int, tuple[np.ndarray, np.ndarray, int]]) -> float:
    """Compute mean AP across classes with at least one ground-truth box."""
    aps = []
    for scores, is_tp, num_gt in per_class.values():
        if num_gt > 0:
            ap = compute_ap(scores, is_tp, num_gt)
            if not math.isnan(ap):
                aps.append(ap)
    return float(np.mean(aps)) if aps else float("nan")


def scale_stratified_metrics(
    conf: np.ndarray, is_tp: np.ndarray, scale_buckets: np.ndarray
) -> dict[str, dict[str, float]]:
    """Report count, precision, D-ECE, and Brier per scale bucket (small/medium/large)."""
    names = {0: "small", 1: "medium", 2: "large"}
    c = np.asarray(conf, dtype=np.float64)
    y = np.asarray(is_tp, dtype=np.float64)
    s = np.asarray(scale_buckets, dtype=np.int64)
    out: dict[str, dict[str, float]] = {}
    for bucket_id, label in names.items():
        mask = s == bucket_id
        cnt = int(mask.sum())
        if cnt == 0:
            out[label] = {"count": 0, "precision": float("nan"), "ece": float("nan"), "brier": float("nan")}
        else:
            out[label] = {
                "count": cnt,
                "precision": float(y[mask].mean()),
                "ece": detection_ece(c[mask], y[mask], bins=10),
                "brier": brier_score(c[mask], y[mask]),
            }
    return out


def bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean, std, and percentile confidence interval via deterministic bootstrap."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan"), "low": float("nan"), "high": float("nan")}
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "std": float(means.std(ddof=1)) if n_resamples > 1 else 0.0,
        "low": float(np.quantile(means, alpha / 2.0)),
        "high": float(np.quantile(means, 1.0 - alpha / 2.0)),
    }


def paired_image_bootstrap_ci(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_resamples: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI for mean(vals_b - vals_a) across matched images."""
    a = np.asarray(vals_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vals_b, dtype=np.float64).reshape(-1)
    if len(a) != len(b):
        raise ValueError("Paired arrays must have identical length.")
    valid = (~np.isnan(a)) & (~np.isnan(b))
    diff = b[valid] - a[valid]
    return bootstrap_ci(diff, n_resamples=n_resamples, alpha=alpha, seed=seed)
