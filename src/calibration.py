"""Zero-retrain post-hoc detection calibrators (M0 through M6 + M_iso + M_kuppers).

All calibrators expose a common .fit(records) / .predict(records) interface and
operate strictly on cached predictions + geometric/quality features fitted on cal_fit.
"""

import numpy as np
import torch
import torch.nn.functional as F

from src.quality import QUALITY_FEATURE_NAMES


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Clamp probabilities to (eps, 1-eps) and map to log-odds."""
    clipped = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z_arr = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_arr))


def _append_class_onehot(
    x_std: np.ndarray, class_ids: np.ndarray, num_classes: int
) -> np.ndarray:
    cls_idx = np.clip(np.asarray(class_ids, dtype=np.int64), 0, num_classes - 1)
    onehot = np.eye(num_classes, dtype=np.float64)[cls_idx]
    return np.column_stack([x_std, onehot])


def _fit_logistic(
    features: np.ndarray,
    targets: np.ndarray,
    l2: float = 1e-4,
    max_iter: int = 120,
    clip_z: float | None = None,
    clip_from: int = 1,
    class_ids: np.ndarray | None = None,
    num_classes: int | None = None,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, int]:
    """Fit L2-regularized logistic regression with standardization and optional z-clipping."""
    x_np = np.asarray(features, dtype=np.float64)
    y_np = np.asarray(targets, dtype=np.float64).reshape(-1)
    mean = x_np.mean(axis=0)
    std = np.where(x_np.std(axis=0) > 1e-6, x_np.std(axis=0), 1.0)
    x_std = (x_np - mean) / std
    if clip_z is not None and x_std.shape[1] > clip_from:
        x_std[:, clip_from:] = np.clip(x_std[:, clip_from:], -clip_z, clip_z)

    resolved_classes = 0
    if class_ids is not None:
        resolved_classes = int(num_classes or (int(np.max(class_ids)) + 1))
        x_std = _append_class_onehot(x_std, class_ids, resolved_classes)

    x_t = torch.tensor(x_std, dtype=torch.float64)
    y_t = torch.tensor(y_np, dtype=torch.float64)
    d = x_t.shape[1]
    w = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)

    optimizer = torch.optim.LBFGS([w, b], lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = x_t @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y_t) + 0.5 * l2 * (w * w).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return (
        w.detach().cpu().numpy(),
        float(b.detach().cpu().item()),
        mean.astype(np.float64),
        std.astype(np.float64),
        resolved_classes,
    )


def _predict_logistic(
    features: np.ndarray,
    params: tuple[np.ndarray, float, np.ndarray, np.ndarray, int],
    clip_z: float | None = None,
    clip_from: int = 1,
    class_ids: np.ndarray | None = None,
) -> np.ndarray:
    w, b, mean, std, resolved_classes = params
    x_std = (np.asarray(features, dtype=np.float64) - mean) / std
    if clip_z is not None and x_std.shape[1] > clip_from:
        x_std[:, clip_from:] = np.clip(x_std[:, clip_from:], -clip_z, clip_z)
    if resolved_classes > 0 and class_ids is not None:
        x_std = _append_class_onehot(x_std, class_ids, resolved_classes)
    return sigmoid(x_std @ w + b)


def _extract_quality_matrix(records: dict[str, np.ndarray]) -> np.ndarray:
    if "quality" in records:
        return np.asarray(records["quality"], dtype=np.float64)
    cols = [np.asarray(records[name], dtype=np.float64) for name in QUALITY_FEATURE_NAMES]
    return np.column_stack(cols)


def _extract_scale_matrix(records: dict[str, np.ndarray]) -> np.ndarray:
    logit_s = safe_logit(records["scores"])
    log_area = np.log(np.clip(records["norm_area"], 1e-6, None))
    log_ar = np.log(np.clip(records["aspect_ratio"], 1e-3, 1e3))
    center_d = np.asarray(records["center_dist"], dtype=np.float64)
    return np.column_stack([logit_s, log_area, log_ar, center_d])


def _extract_kuppers_matrix(records: dict[str, np.ndarray]) -> np.ndarray:
    logit_s = safe_logit(records["scores"])
    if all(k in records for k in ("box_cx", "box_cy", "box_w", "box_h")):
        cx = np.asarray(records["box_cx"], dtype=np.float64)
        cy = np.asarray(records["box_cy"], dtype=np.float64)
        w = np.asarray(records["box_w"], dtype=np.float64)
        h = np.asarray(records["box_h"], dtype=np.float64)
    else:
        area = np.clip(np.asarray(records["norm_area"], dtype=np.float64), 1e-6, 1.0)
        ar = np.clip(np.asarray(records["aspect_ratio"], dtype=np.float64), 1e-3, 1e3)
        w = np.clip(np.sqrt(area * ar), 0.0, 1.0)
        h = np.clip(np.sqrt(area / ar), 0.0, 1.0)
        cd = np.asarray(records["center_dist"], dtype=np.float64)
        cx = np.clip(0.5 + cd / np.sqrt(2.0), 0.0, 1.0)
        cy = np.full_like(cx, 0.5)
    return np.column_stack([logit_s, cx, cy, w, h])


class RawCalibrator:
    """M0: unmodified detector confidence scores."""

    name = "M0_raw"

    def fit(self, records: dict[str, np.ndarray]) -> "RawCalibrator":
        return self

    def predict(self, records: dict[str, np.ndarray]) -> np.ndarray:
        return np.clip(np.asarray(records["scores"], dtype=np.float64), 0.0, 1.0)


class PlattCalibrator:
    """M1: global 1D Platt scaling on logit(score)."""

    name = "M1_platt"

    def __init__(self, l2: float = 1e-4):
        self.l2 = l2
        self._params = None

    def fit(self, records: dict[str, np.ndarray]) -> "PlattCalibrator":
        x = safe_logit(records["scores"]).reshape(-1, 1)
        y = np.asarray(records["is_tp"], dtype=np.float64)
        self._params = _fit_logistic(x, y, l2=self.l2)
        return self

    def predict(self, records: dict[str, np.ndarray]) -> np.ndarray:
        x = safe_logit(records["scores"]).reshape(-1, 1)
        return _predict_logistic(x, self._params)


class ClasswisePlattCalibrator:
    """M2: per-class Platt scaling with fallback to global Platt on rare classes."""

    name = "M2_class_platt"

    def __init__(self, l2: float = 1e-4, min_samples: int = 30):
        self.l2 = l2
        self.min_samples = min_samples
        self._global_params = None
        self._class_params: dict[int, tuple] = {}

    def fit(self, records: dict[str, np.ndarray]) -> "ClasswisePlattCalibrator":
        x_all = safe_logit(records["scores"]).reshape(-1, 1)
        y_all = np.asarray(records["is_tp"], dtype=np.float64)
        c_all = np.asarray(records["class_ids"], dtype=np.int64)
        self._global_params = _fit_logistic(x_all, y_all, l2=self.l2)
        self._class_params = {}
        for cls_id in np.unique(c_all):
            mask = c_all == cls_id
            y_cls = y_all[mask]
            if int(mask.sum()) >= self.min_samples and len(np.unique(y_cls)) >= 2:
                self._class_params[int(cls_id)] = _fit_logistic(x_all[mask], y_cls, l2=self.l2)
        return self

    def predict(self, records: dict[str, np.ndarray]) -> np.ndarray:
        x_all = safe_logit(records["scores"]).reshape(-1, 1)
        c_all = np.asarray(records["class_ids"], dtype=np.int64)
        out = _predict_logistic(x_all, self._global_params)
        for cls_id, params in self._class_params.items():
            mask = c_all == cls_id
            if np.any(mask):
                out[mask] = _predict_logistic(x_all[mask], params)
        return out


class ScaleAwareCalibrator:
    """M3: logistic calibrator over [logit(score), log(norm_area), log(aspect), center_dist]."""

    name = "M3_scale"

    def __init__(self, l2: float = 1e-4):
        self.l2 = l2
        self._params = None

    def _features(self, records: dict[str, np.ndarray]) -> np.ndarray:
        return _extract_scale_matrix(records)

    def fit(self, records: dict[str, np.ndarray]) -> "ScaleAwareCalibrator":
        x = self._features(records)
        y = np.asarray(records["is_tp"], dtype=np.float64)
        self._params = _fit_logistic(x, y, l2=self.l2)
        return self

    def predict(self, records: dict[str, np.ndarray]) -> np.ndarray:
        return _predict_logistic(self._features(records), self._params)


class ScaleQualityCalibrator:
    """M4: scale features + z-clipped 7D no-reference image quality features."""

    name = "M4_scale_quality"

    def __init__(self, l2: float = 1e-4, clip_z: float = 3.0):
        self.l2 = l2
        self.clip_z = clip_z
        self._params = None

    def _features(self, records: dict[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([_extract_scale_matrix(records), _extract_quality_matrix(records)])

    def fit(self, records: dict[str, np.ndarray]) -> "ScaleQualityCalibrator":
        x = self._features(records)
        y = np.asarray(records["is_tp"], dtype=np.float64)
        self._params = _fit_logistic(x, y, l2=self.l2, clip_z=self.clip_z, clip_from=1)
        return self

    def predict(self, records: dict[str, np.ndarray]) -> np.ndarray:
        return _predict_logistic(self._features(records), self._params, clip_z=self.clip_z, clip_from=1)


class PromptConsistencyCalibrator:
    """M5: M4 + multi-prompt score dispersion and box agreement (falls back to M4 if absent)."""

    name = "M5_scale_quality_prompt"

    def __init__(self, l2: float = 1e-4, clip_z: float = 3.0):
        self.l2 = l2
        self.clip_z = clip_z
        self._has_prompt_feats = False
        self._params = None

    def _features(self, records: dict[str, np.ndarray], with_prompt: bool) -> np.ndarray:
        base = np.column_stack([_extract_scale_matrix(records), _extract_quality_matrix(records)])
        if not with_prompt:
            return base
        p_std = np.asarray(records["prompt_score_std"], dtype=np.float64)
        p_agree = np.asarray(records["prompt_iou_agree"], dtype=np.float64)
        return np.column_stack([base, p_std, p_agree])

    def fit(self, records: dict[str, np.ndarray]) -> "PromptConsistencyCalibrator":
        self._has_prompt_feats = (
            "prompt_score_std" in records and "prompt_iou_agree" in records
        )
        x = self._features(records, self._has_prompt_feats)
        y = np.asarray(records["is_tp"], dtype=np.float64)
        self._params = _fit_logistic(x, y, l2=self.l2, clip_z=self.clip_z, clip_from=1)
        return self

    def predict(self, records: dict[str, np.ndarray]) -> np.ndarray:
        use_prompt = (
            self._has_prompt_feats
            and "prompt_score_std" in records
            and "prompt_iou_agree" in records
        )
        return _predict_logistic(
            self._features(records, use_prompt), self._params, clip_z=self.clip_z, clip_from=1
        )


class ClassScaleQualityPromptCalibrator:
    """M6: Full Cautious-OVD calibrator (class intercepts + scale + z-clipped quality + prompt)."""

    name = "M6_class_scale_quality_prompt"

    def __init__(self, l2: float = 1e-4, clip_z: float = 3.0):
        self.l2 = l2
        self.clip_z = clip_z
        self._has_prompt_feats = False
        self._params = None

    def _features(self, records: dict[str, np.ndarray], with_prompt: bool) -> np.ndarray:
        base = np.column_stack([_extract_scale_matrix(records), _extract_quality_matrix(records)])
        if not with_prompt:
            return base
        p_std = np.asarray(records["prompt_score_std"], dtype=np.float64)
        p_agree = np.asarray(records["prompt_iou_agree"], dtype=np.float64)
        return np.column_stack([base, p_std, p_agree])

    def fit(self, records: dict[str, np.ndarray]) -> "ClassScaleQualityPromptCalibrator":
        self._has_prompt_feats = (
            "prompt_score_std" in records and "prompt_iou_agree" in records
        )
        x = self._features(records, self._has_prompt_feats)
        y = np.asarray(records["is_tp"], dtype=np.float64)
        c_ids = np.asarray(records["class_ids"], dtype=np.int64)
        self._params = _fit_logistic(
            x, y, l2=self.l2, clip_z=self.clip_z, clip_from=1, class_ids=c_ids
        )
        return self

    def predict(self, records: dict[str, np.ndarray]) -> np.ndarray:
        use_prompt = (
            self._has_prompt_feats
            and "prompt_score_std" in records
            and "prompt_iou_agree" in records
        )
        c_ids = np.asarray(records["class_ids"], dtype=np.int64)
        return _predict_logistic(
            self._features(records, use_prompt),
            self._params,
            clip_z=self.clip_z,
            clip_from=1,
            class_ids=c_ids,
        )


def _fit_pava_isotonic(scores: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Pool Adjacent Violators Algorithm (PAVA) for 1D isotonic regression."""
    x = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    if len(x) == 0:
        return np.array([0.0, 1.0], dtype=np.float64), np.array([0.5, 0.5], dtype=np.float64)

    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ys = y[order]

    # Stack of [sum_y, count, x_min, x_max]
    blocks: list[list[float]] = []
    for xi, yi in zip(xs, ys):
        if blocks and blocks[-1][3] == xi:
            blocks[-1][0] += float(yi)
            blocks[-1][1] += 1.0
        else:
            blocks.append([float(yi), 1.0, float(xi), float(xi)])
        while len(blocks) >= 2:
            m_prev = blocks[-2][0] / blocks[-2][1]
            m_curr = blocks[-1][0] / blocks[-1][1]
            if m_prev <= m_curr:
                break
            last = blocks.pop()
            blocks[-1][0] += last[0]
            blocks[-1][1] += last[1]
            blocks[-1][3] = last[3]

    knots_x = np.asarray([0.5 * (b[2] + b[3]) for b in blocks], dtype=np.float64)
    knots_y = np.clip(np.asarray([b[0] / b[1] for b in blocks], dtype=np.float64), 0.0, 1.0)
    return knots_x, knots_y


class IsotonicCalibrator:
    """M_iso: non-parametric 1D monotonic isotonic regression baseline (PAVA)."""

    name = "M_iso_isotonic"

    def __init__(self):
        self._knots_x = np.array([0.0, 1.0], dtype=np.float64)
        self._knots_y = np.array([0.5, 0.5], dtype=np.float64)

    def fit(self, records: dict[str, np.ndarray]) -> "IsotonicCalibrator":
        self._knots_x, self._knots_y = _fit_pava_isotonic(records["scores"], records["is_tp"])
        return self

    def predict(self, records: dict[str, np.ndarray]) -> np.ndarray:
        x = np.clip(np.asarray(records["scores"], dtype=np.float64), 0.0, 1.0)
        return np.clip(np.interp(x, self._knots_x, self._knots_y), 0.0, 1.0)


class KuppersBoxGeometryCalibrator:
    """M_kuppers: Küppers et al. (CVPRW 2020) multivariate logistic on [logit(s), cx, cy, w, h]."""

    name = "M_kuppers_box"

    def __init__(self, l2: float = 1e-4):
        self.l2 = l2
        self._params = None

    def fit(self, records: dict[str, np.ndarray]) -> "KuppersBoxGeometryCalibrator":
        x = _extract_kuppers_matrix(records)
        y = np.asarray(records["is_tp"], dtype=np.float64)
        self._params = _fit_logistic(x, y, l2=self.l2)
        return self

    def predict(self, records: dict[str, np.ndarray]) -> np.ndarray:
        return _predict_logistic(_extract_kuppers_matrix(records), self._params)


CALIBRATORS = {
    "M0": RawCalibrator,
    "M1": PlattCalibrator,
    "M_iso": IsotonicCalibrator,
    "M_kuppers": KuppersBoxGeometryCalibrator,
    "M2": ClasswisePlattCalibrator,
    "M3": ScaleAwareCalibrator,
    "M4": ScaleQualityCalibrator,
    "M5": PromptConsistencyCalibrator,
    "M6": ClassScaleQualityPromptCalibrator,
}
