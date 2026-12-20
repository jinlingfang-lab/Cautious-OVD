"""Conformal Risk Control (CRC), Quality-Weighted CRC, and Mondrian CRC (C0–C4)."""

import numpy as np
import torch
import torch.nn.functional as F


def image_fnr_at_threshold(
    gt_matched_scores_list: list[np.ndarray], threshold: float
) -> np.ndarray:
    """Compute per-image False Negative Rate at detection score threshold tau.

    Only images with >= 1 relevant ground-truth object contribute to FNR.
    Because a GT is retained iff matched_score >= tau, L_i(tau) is non-decreasing
    with tau (equivalently non-increasing as tau decreases).
    """
    fnrs = []
    for matched_scores in gt_matched_scores_list:
        arr = np.asarray(matched_scores, dtype=np.float64)
        if len(arr) == 0:
            continue
        missed = np.sum(arr < threshold)
        fnrs.append(float(missed) / float(len(arr)))
    return np.asarray(fnrs, dtype=np.float64)


def box_fdr_at_threshold(
    scores_list: list[np.ndarray], is_tp_list: list[np.ndarray], threshold: float
) -> np.ndarray:
    """Compute per-image False Discovery Proportion among retained boxes."""
    fdrs = []
    for scores, is_tp in zip(scores_list, is_tp_list):
        s = np.asarray(scores, dtype=np.float64)
        tp = np.asarray(is_tp, dtype=np.float64)
        kept = s >= threshold
        cnt = int(kept.sum())
        if cnt == 0:
            fdrs.append(0.0)
        else:
            fp_cnt = float(cnt) - float(tp[kept].sum())
            fdrs.append(fp_cnt / float(cnt))
    return np.asarray(fdrs, dtype=np.float64)


def fppi_at_threshold(
    scores_list: list[np.ndarray], is_tp_list: list[np.ndarray], threshold: float
) -> np.ndarray:
    """Compute per-image False Positives Per Image (FPPI) among retained boxes."""
    fppis = []
    for scores, is_tp in zip(scores_list, is_tp_list):
        s = np.asarray(scores, dtype=np.float64)
        tp = np.asarray(is_tp, dtype=np.float64)
        kept = s >= threshold
        cnt = int(kept.sum())
        if cnt == 0:
            fppis.append(0.0)
        else:
            fppis.append(float(cnt) - float(tp[kept].sum()))
    return np.asarray(fppis, dtype=np.float64)


def filter_detectable_gt(
    gt_matched_scores_list: list[np.ndarray], conditional: bool = True
) -> list[np.ndarray]:
    """Filter matched GT arrays, optionally keeping only matched/detectable objects (score >= 0).

    When conditional=True, the resulting risk estimand is *post-proposal FNR among
    detector-matched GT objects* (not unconditional total recall miss rate).
    """
    if not conditional:
        return [np.asarray(g, dtype=np.float64) for g in gt_matched_scores_list]
    out = []
    for g in gt_matched_scores_list:
        arr = np.asarray(g, dtype=np.float64)
        out.append(arr[arr >= 0.0])
    return out


def retention_coverage_at_threshold(
    scores_list: list[np.ndarray], threshold: float
) -> float:
    """Fraction of candidate detections retained at threshold tau."""
    total = 0
    kept = 0
    for scores in scores_list:
        arr = np.asarray(scores, dtype=np.float64)
        total += len(arr)
        kept += int(np.sum(arr >= threshold))
    return float(kept) / float(total) if total > 0 else 0.0


class FixedThresholdSelector:
    """C0: heuristic validation threshold targeting fixed detection retention coverage."""

    name = "C0_fixed_cov90"

    def __init__(self, target_coverage: float = 0.90):
        self.target_coverage = target_coverage
        self.threshold = 0.5

    def fit(self, scores_list: list[np.ndarray]) -> "FixedThresholdSelector":
        non_empty = [np.asarray(s, dtype=np.float64) for s in scores_list if len(s) > 0]
        if not non_empty:
            self.threshold = 0.5
        else:
            all_scores = np.concatenate(non_empty)
            q = max(0.0, min(1.0, 1.0 - self.target_coverage))
            self.threshold = float(np.quantile(all_scores, q))
        return self


class SplitConformalRiskController:
    """C1/C2: exact Angelopoulos et al. (ICLR 2024) Split Conformal Risk Control."""

    name = "C1_split_crc"

    def __init__(self, alpha: float = 0.10, bound: float = 1.0, num_grid: int = 1001):
        self.alpha = float(alpha)
        self.bound = float(bound)
        self.num_grid = int(num_grid)
        self.threshold = 0.0

    def fit(self, gt_matched_scores_list: list[np.ndarray]) -> "SplitConformalRiskController":
        valid = [np.asarray(g, dtype=np.float64) for g in gt_matched_scores_list if len(g) > 0]
        n = len(valid)
        if n == 0:
            self.threshold = 0.0
            return self

        grid = np.linspace(1.0, 0.0, self.num_grid)
        chosen = 0.0
        for tau in grid:
            losses = image_fnr_at_threshold(valid, float(tau))
            ub = (float(losses.sum()) + self.bound) / float(n + 1)
            if ub <= self.alpha + 1e-12:
                chosen = float(tau)
                break
        self.threshold = chosen
        return self


def _estimate_quality_density_ratio(
    cal_quality: np.ndarray,
    target_quality: np.ndarray,
    l2: float = 1e-1,
    min_w: float = 0.1,
    max_w: float = 10.0,
) -> np.ndarray:
    """Estimate w(q) = p_target(q) / p_cal(q) via regularized domain classifier."""
    q_cal = np.asarray(cal_quality, dtype=np.float64)
    q_tgt = np.asarray(target_quality, dtype=np.float64)
    if len(q_cal) == 0 or len(q_tgt) == 0:
        return np.ones(len(q_cal), dtype=np.float64)

    x_all = np.vstack([q_cal, q_tgt])
    y_all = np.concatenate([np.zeros(len(q_cal)), np.ones(len(q_tgt))])
    mean = x_all.mean(axis=0)
    std = np.where(x_all.std(axis=0) > 1e-6, x_all.std(axis=0), 1.0)
    x_std = (x_all - mean) / std

    x_t = torch.tensor(x_std, dtype=torch.float64)
    y_t = torch.tensor(y_all, dtype=torch.float64)
    w = torch.zeros(x_t.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)

    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = x_t @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y_t) + 0.5 * l2 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        cal_std = torch.tensor((q_cal - mean) / std, dtype=torch.float64)
        logits_cal = (cal_std @ w + b).clamp(-20.0, 20.0)
        prior_ratio = float(len(q_cal)) / float(len(q_tgt))
        ratios = torch.exp(logits_cal).cpu().numpy() * prior_ratio
    return np.clip(ratios, min_w, max_w)


class QualityWeightedCRC:
    """C3: Transductive batch-level quality-weighted CRC heuristic.

    Estimates density ratios w(q) = p_target(q) / p_cal(q) from unlabeled target-domain
    image-quality statistics in bulk and clips weights to [min_weight, max_weight].
    """

    name = "C3_quality_weighted_crc"

    def __init__(
        self,
        alpha: float = 0.10,
        bound: float = 1.0,
        num_grid: int = 1001,
        min_weight: float = 0.1,
        max_weight: float = 10.0,
    ):
        self.alpha = float(alpha)
        self.bound = float(bound)
        self.num_grid = int(num_grid)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.threshold = 0.0
        self.weights_ = np.zeros(0, dtype=np.float64)

    def fit(
        self,
        gt_matched_scores_list: list[np.ndarray],
        cal_quality: np.ndarray,
        target_quality: np.ndarray,
    ) -> "QualityWeightedCRC":
        valid_pairs = [
            (np.asarray(g, dtype=np.float64), cal_quality[i])
            for i, g in enumerate(gt_matched_scores_list)
            if len(g) > 0
        ]
        if not valid_pairs:
            self.threshold = 0.0
            self.weights_ = np.zeros(0, dtype=np.float64)
            return self

        valid_gt = [p[0] for p in valid_pairs]
        valid_q = np.stack([p[1] for p in valid_pairs], axis=0)
        weights = _estimate_quality_density_ratio(
            valid_q,
            target_quality,
            min_w=self.min_weight,
            max_w=self.max_weight,
        )
        self.weights_ = weights
        w_sum = float(weights.sum())
        w_max = float(weights.max())

        grid = np.linspace(1.0, 0.0, self.num_grid)
        chosen = 0.0
        for tau in grid:
            losses = image_fnr_at_threshold(valid_gt, float(tau))
            ub = (float(np.sum(weights * losses)) + w_max * self.bound) / (w_sum + w_max)
            if ub <= self.alpha + 1e-12:
                chosen = float(tau)
                break
        self.threshold = chosen
        return self


class MondrianConformalRiskController:
    """C4: Class-conditional (Mondrian) Split CRC with global fallback for rare classes."""

    name = "C4_mondrian_crc"

    def __init__(
        self,
        alpha: float = 0.10,
        bound: float = 1.0,
        num_grid: int = 1001,
        min_class_images: int = 20,
    ):
        self.alpha = float(alpha)
        self.bound = float(bound)
        self.num_grid = int(num_grid)
        self.min_class_images = int(min_class_images)
        self.global_threshold = 0.0
        self.class_thresholds: dict[int, float] = {}

    def fit(
        self,
        gt_matched_scores_list: list[np.ndarray],
        gt_classes_list: list[np.ndarray],
    ) -> "MondrianConformalRiskController":
        global_ctrl = SplitConformalRiskController(
            alpha=self.alpha, bound=self.bound, num_grid=self.num_grid
        ).fit(gt_matched_scores_list)
        self.global_threshold = float(global_ctrl.threshold)

        per_cls_lists: dict[int, list[np.ndarray]] = {}
        for gt_s, gt_c in zip(gt_matched_scores_list, gt_classes_list):
            s_arr = np.asarray(gt_s, dtype=np.float64)
            c_arr = np.asarray(gt_c, dtype=np.int64)
            for cid in np.unique(c_arr):
                mask = c_arr == cid
                if np.any(mask):
                    per_cls_lists.setdefault(int(cid), []).append(s_arr[mask])

        self.class_thresholds = {}
        for cid, g_list in per_cls_lists.items():
            if len(g_list) >= self.min_class_images:
                ctrl = SplitConformalRiskController(
                    alpha=self.alpha, bound=self.bound, num_grid=self.num_grid
                ).fit(g_list)
                self.class_thresholds[cid] = float(ctrl.threshold)
        return self

    def eval_metrics(
        self,
        scores_list: list[np.ndarray],
        tp_list: list[np.ndarray],
        det_classes_list: list[np.ndarray],
        gt_scores_list: list[np.ndarray],
        gt_classes_list: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute per-image (fnrs, fdrs, fppis) and overall retention coverage."""
        fnrs: list[float] = []
        for g_s, g_c in zip(gt_scores_list, gt_classes_list):
            s_arr = np.asarray(g_s, dtype=np.float64)
            c_arr = np.asarray(g_c, dtype=np.int64)
            if len(s_arr) == 0:
                continue
            taus = np.asarray(
                [self.class_thresholds.get(int(c), self.global_threshold) for c in c_arr],
                dtype=np.float64,
            )
            fnrs.append(float(np.sum(s_arr < taus)) / float(len(s_arr)))

        fdrs: list[float] = []
        fppis: list[float] = []
        total = 0
        kept_total = 0
        for s, tp, dc in zip(scores_list, tp_list, det_classes_list):
            s_arr = np.asarray(s, dtype=np.float64)
            tp_arr = np.asarray(tp, dtype=np.float64)
            c_arr = np.asarray(dc, dtype=np.int64)
            total += len(s_arr)
            if len(s_arr) == 0:
                fdrs.append(0.0)
                fppis.append(0.0)
                continue
            taus = np.asarray(
                [self.class_thresholds.get(int(c), self.global_threshold) for c in c_arr],
                dtype=np.float64,
            )
            kept = s_arr >= taus
            cnt = int(kept.sum())
            kept_total += cnt
            if cnt == 0:
                fdrs.append(0.0)
                fppis.append(0.0)
            else:
                fp_cnt = float(cnt) - float(tp_arr[kept].sum())
                fdrs.append(fp_cnt / float(cnt))
                fppis.append(fp_cnt)

        cov = float(kept_total) / float(total) if total > 0 else 0.0
        return (
            np.asarray(fnrs, dtype=np.float64),
            np.asarray(fdrs, dtype=np.float64),
            np.asarray(fppis, dtype=np.float64),
            cov,
        )
