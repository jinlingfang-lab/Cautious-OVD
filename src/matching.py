"""Standardized greedy 1-to-1 IoU matching and geometric box feature extraction."""

import numpy as np


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between xyxy box arrays [N, 4] and [M, 4]."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]

    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def scale_bucket(area_px: float) -> int:
    """COCO scale bucket: 0=small (<32^2), 1=medium (32^2..96^2), 2=large (>=96^2)."""
    if area_px < 32.0 * 32.0:
        return 0
    if area_px < 96.0 * 96.0:
        return 1
    return 2


def match_image_detections(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_classes: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    image_wh: tuple[int, int],
    iou_threshold: float = 0.5,
) -> dict[str, np.ndarray]:
    """Perform per-class greedy 1-to-1 matching sorted by descending score.

    Returns per-prediction TP flags, matched IoUs, geometric features, and
    per-GT matched score (-1.0 if missed) for exact FNR calculation at any threshold.
    """
    p_boxes = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
    p_scores = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
    p_classes = np.asarray(pred_classes, dtype=np.int64).reshape(-1)
    g_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
    g_classes = np.asarray(gt_classes, dtype=np.int64).reshape(-1)

    n_pred = len(p_boxes)
    n_gt = len(g_boxes)
    w_img = max(1.0, float(image_wh[0]))
    h_img = max(1.0, float(image_wh[1]))
    img_area = w_img * h_img

    is_tp = np.zeros(n_pred, dtype=np.int8)
    matched_iou = np.zeros(n_pred, dtype=np.float32)
    gt_matched_scores = np.full(n_gt, -1.0, dtype=np.float32)
    gt_matched_pred_idx = np.full(n_gt, -1, dtype=np.int32)

    if n_pred > 0:
        pw = np.clip(p_boxes[:, 2] - p_boxes[:, 0], 1e-3, None)
        ph = np.clip(p_boxes[:, 3] - p_boxes[:, 1], 1e-3, None)
        areas_px = pw * ph
        scale_buckets = np.array([scale_bucket(float(a)) for a in areas_px], dtype=np.int8)
        norm_area = (areas_px / img_area).astype(np.float32)
        aspect_ratio = (pw / ph).astype(np.float32)
        cx = (p_boxes[:, 0] + p_boxes[:, 2]) * 0.5 / w_img - 0.5
        cy = (p_boxes[:, 1] + p_boxes[:, 3]) * 0.5 / h_img - 0.5
        center_dist = np.sqrt(cx * cx + cy * cy).astype(np.float32)
    else:
        scale_buckets = np.zeros(0, dtype=np.int8)
        norm_area = np.zeros(0, dtype=np.float32)
        aspect_ratio = np.zeros(0, dtype=np.float32)
        center_dist = np.zeros(0, dtype=np.float32)

    if n_pred > 0 and n_gt > 0:
        unique_classes = np.unique(p_classes)
        for cls_id in unique_classes:
            p_idx = np.where(p_classes == cls_id)[0]
            g_idx = np.where(g_classes == cls_id)[0]
            if len(g_idx) == 0:
                continue
            order = p_idx[np.argsort(-p_scores[p_idx], kind="mergesort")]
            iou_mat = box_iou(p_boxes[order], g_boxes[g_idx])
            gt_taken = np.zeros(len(g_idx), dtype=bool)
            for row_i, pred_i in enumerate(order):
                ious = iou_mat[row_i].copy()
                ious[gt_taken] = -1.0
                best_j = int(np.argmax(ious))
                best_iou = float(ious[best_j])
                if best_iou >= iou_threshold:
                    gt_taken[best_j] = True
                    is_tp[pred_i] = 1
                    matched_iou[pred_i] = best_iou
                    gt_matched_scores[g_idx[best_j]] = p_scores[pred_i]
                    gt_matched_pred_idx[g_idx[best_j]] = int(pred_i)

    return {
        "is_tp": is_tp,
        "matched_iou": matched_iou,
        "scale_bucket": scale_buckets,
        "norm_area": norm_area,
        "aspect_ratio": aspect_ratio,
        "center_dist": center_dist,
        "gt_matched_scores": gt_matched_scores,
        "gt_matched_pred_idx": gt_matched_pred_idx,
    }
