"""Local benchmark runner over cached predictions (or --synthetic-demo).

Evaluates calibrators M0-M6 + M_iso + M_kuppers and conformal controllers C0-C4 with a strict
scene-disjoint split inside cal_clean (cal_fit for calibrators, cal_crc for CRC),
producing summary.json, tables.md, and publication figures.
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

from src.calibration import CALIBRATORS, sigmoid
from src.conformal import (
    FixedThresholdSelector,
    MondrianConformalRiskController,
    QualityWeightedCRC,
    SplitConformalRiskController,
    box_fdr_at_threshold,
    filter_detectable_gt,
    fppi_at_threshold,
    image_fnr_at_threshold,
    retention_coverage_at_threshold,
)
from src.data.splits import scene_key, split_calibration_rows
from src.metrics import (
    binary_nll,
    bootstrap_ci,
    brier_score,
    compute_map,
    detection_aurc,
    detection_ece,
    failure_auroc,
    paired_image_bootstrap_ci,
    scale_2d_detection_ece,
    scale_stratified_metrics,
)
from src.visualize import (
    plot_conformal_risk_summary,
    plot_reliability_diagram,
    plot_scale_ece_bars,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run M0-M6 + M_iso + M_kuppers calibration and C0-C4 conformal benchmark.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Directory with <split>.jsonl.gz/.parquet files.")
    parser.add_argument("--synthetic-demo", action="store_true", help="Run full pipeline on synthetic shifted caches.")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--crc-mode", choices=["conditional", "total"], default="conditional")
    parser.add_argument("--safety-critical-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-resamples", type=int, default=500)
    return parser.parse_args()


def _read_cache_file(path: Path) -> list[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_cache_dir(cache_dir: Path) -> dict[str, list[dict]]:
    splits: dict[str, list[dict]] = {}
    for ext in (".jsonl.gz", ".parquet"):
        for file_path in sorted(cache_dir.glob(f"*{ext}")):
            name = file_path.name[: -len(ext)]
            splits[name] = _read_cache_file(file_path)
    if "cal_clean" not in splits:
        raise FileNotFoundError(f"Expected cal_clean cache in {cache_dir}")
    return splits


def _generate_synthetic_domain(
    rng: np.random.Generator,
    n_images: int,
    quality_shift: np.ndarray,
    blur_penalty: float,
    num_classes: int = 10,
) -> list[dict]:
    rows: list[dict] = []
    for i in range(n_images):
        q = rng.normal(loc=quality_shift, scale=np.array([0.45, 0.08, 0.04, 0.06, 0.04, 0.015, 0.08]))
        q = q.astype(np.float32)
        n_gt = int(rng.integers(2, 6))
        n_det = int(rng.integers(n_gt + 4, n_gt + 12))

        norm_area = np.exp(rng.uniform(np.log(3e-4), np.log(8e-2), size=n_det)).astype(np.float32)
        aspect_ratio = np.exp(rng.normal(0.0, 0.35, size=n_det)).astype(np.float32)
        center_dist = rng.uniform(0.0, 0.65, size=n_det).astype(np.float32)
        scale_bucket = np.where(
            norm_area < 0.0012, 0, np.where(norm_area < 0.01, 1, 2)
        ).astype(np.int8)
        class_ids = rng.integers(0, num_classes, size=n_det, dtype=np.int64)

        raw_logit = rng.normal(0.4, 1.35, size=n_det)
        raw_scores = sigmoid(raw_logit).astype(np.float32)
        prompt_std = np.clip(rng.normal(0.08 + 0.04 * (scale_bucket == 0), 0.03, size=n_det), 0.005, 0.45).astype(np.float32)
        prompt_agree = np.clip(1.0 - 1.5 * prompt_std + rng.normal(0.0, 0.08, size=n_det), 0.1, 1.0).astype(np.float32)

        # True TP log-odds depend on raw logit, target scale, image quality, and prompt agreement.
        true_logit = (
            0.90 * raw_logit
            + 0.45 * (np.log(norm_area) + 5.5)
            - blur_penalty * max(0.0, 4.0 - float(q[0]))
            - 2.2 * float(q[5])
            + 1.1 * (prompt_agree - 0.7)
            + 0.15
        )
        tp_prob = sigmoid(true_logit)
        is_tp = (rng.uniform(0.0, 1.0, size=n_det) < tp_prob).astype(np.int8)

        tp_indices = np.where(is_tp == 1)[0]
        # Order matched TPs from highest score downward so realistic recall holds
        tp_indices = tp_indices[np.argsort(-raw_scores[tp_indices])]
        gt_matched_idx = np.full(n_gt, -1, dtype=np.int32)
        gt_matched_scores = np.full(n_gt, -1.0, dtype=np.float32)
        take = min(n_gt, len(tp_indices))
        for g_i in range(take):
            p_i = int(tp_indices[g_i])
            gt_matched_idx[g_i] = p_i
            gt_matched_scores[g_i] = float(raw_scores[p_i])

        img_w, img_h = 1280.0, 720.0
        w_px = np.clip(np.sqrt(norm_area * img_w * img_h * aspect_ratio), 2.0, img_w)
        h_px = np.clip(np.sqrt(norm_area * img_w * img_h / aspect_ratio), 2.0, img_h)
        angles = rng.uniform(0.0, 2.0 * np.pi, size=n_det)
        diag = np.hypot(img_w, img_h)
        cx_px = np.clip(0.5 * img_w + center_dist * diag * 0.5 * np.cos(angles), 0.5 * w_px, img_w - 0.5 * w_px)
        cy_px = np.clip(0.5 * img_h + center_dist * diag * 0.5 * np.sin(angles), 0.5 * h_px, img_h - 0.5 * h_px)
        boxes = np.column_stack(
            [
                cx_px - 0.5 * w_px,
                cy_px - 0.5 * h_px,
                cx_px + 0.5 * w_px,
                cy_px + 0.5 * h_px,
            ]
        ).astype(np.float32)

        rows.append(
            {
                "image_id": f"syn_{blur_penalty:.1f}_{i:05d}.jpg",
                "dataset": "synthetic",
                "weather": "clear" if blur_penalty == 0.0 else "adverse",
                "timeofday": "daytime",
                "width": 1280,
                "height": 720,
                "quality": q.tolist(),
                "boxes": boxes.tolist(),
                "scores": raw_scores.tolist(),
                "class_ids": class_ids.tolist(),
                "is_tp": is_tp.tolist(),
                "matched_iou": (is_tp * 0.75).astype(np.float32).tolist(),
                "scale_bucket": scale_bucket.tolist(),
                "norm_area": norm_area.tolist(),
                "aspect_ratio": aspect_ratio.tolist(),
                "center_dist": center_dist.tolist(),
                "prompt_score_std": prompt_std.tolist(),
                "prompt_iou_agree": prompt_agree.tolist(),
                "gt_classes": rng.integers(0, num_classes, size=n_gt, dtype=np.int64).tolist(),
                "gt_matched_scores": gt_matched_scores.tolist(),
                "gt_matched_pred_idx": gt_matched_idx.tolist(),
            }
        )
    return rows


def _generate_synthetic_suite(seed: int) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)
    clean_q = np.array([4.8, 0.48, 0.19, 0.05, 0.04, 0.015, 0.28])
    night_q = np.array([3.9, 0.18, 0.12, 0.45, 0.06, 0.055, 0.20])
    rain_q = np.array([3.4, 0.36, 0.14, 0.15, 0.05, 0.045, 0.16])
    fog_q = np.array([2.8, 0.58, 0.09, 0.03, 0.12, 0.025, 0.09])
    return {
        "cal_clean": _generate_synthetic_domain(rng, 400, clean_q, blur_penalty=0.0),
        "test_id_clear_day": _generate_synthetic_domain(rng, 300, clean_q, blur_penalty=0.0),
        "test_shift_night": _generate_synthetic_domain(rng, 300, night_q, blur_penalty=0.45),
        "test_shift_rain": _generate_synthetic_domain(rng, 300, rain_q, blur_penalty=0.60),
        "test_shift_fog_snow": _generate_synthetic_domain(rng, 300, fog_q, blur_penalty=0.75),
    }


def _flatten_split(rows: list[dict]) -> dict[str, np.ndarray]:
    fields = [
        "scores",
        "class_ids",
        "is_tp",
        "scale_bucket",
        "norm_area",
        "aspect_ratio",
        "center_dist",
        "prompt_score_std",
        "prompt_iou_agree",
    ]
    out: dict[str, list] = {k: [] for k in fields}
    box_geom: dict[str, list] = {k: [] for k in ("box_cx", "box_cy", "box_w", "box_h")}
    q_list = []
    offsets = []
    cursor = 0
    for row in rows:
        n = len(row["scores"])
        offsets.append((cursor, cursor + n))
        cursor += n
        if n > 0:
            for k in fields:
                if k in row:
                    out[k].append(np.asarray(row[k]))
            w_img = max(float(row.get("width", 1.0)), 1.0)
            h_img = max(float(row.get("height", 1.0)), 1.0)
            boxes = np.asarray(row.get("boxes", np.zeros((n, 4))), dtype=np.float64).reshape(n, 4)
            box_geom["box_cx"].append(np.clip(0.5 * (boxes[:, 0] + boxes[:, 2]) / w_img, 0.0, 1.0))
            box_geom["box_cy"].append(np.clip(0.5 * (boxes[:, 1] + boxes[:, 3]) / h_img, 0.0, 1.0))
            box_geom["box_w"].append(np.clip((boxes[:, 2] - boxes[:, 0]) / w_img, 0.0, 1.0))
            box_geom["box_h"].append(np.clip((boxes[:, 3] - boxes[:, 1]) / h_img, 0.0, 1.0))
            q_row = np.asarray(row["quality"], dtype=np.float32)
            q_list.append(np.repeat(q_row[None, :], n, axis=0))

    packed: dict[str, np.ndarray] = {}
    for k, chunks in out.items():
        if chunks:
            packed[k] = np.concatenate(chunks, axis=0)
    for k, chunks in box_geom.items():
        packed[k] = np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=np.float64)
    packed["quality"] = np.vstack(q_list) if q_list else np.zeros((0, 7), dtype=np.float32)
    packed["_offsets"] = np.asarray(offsets, dtype=np.int64)
    return packed


def _split_scores_per_image(rows: list[dict], flat_scores: np.ndarray, offsets: np.ndarray):
    scores_list = []
    tp_list = []
    gt_scores_list = []
    for i, row in enumerate(rows):
        start, end = int(offsets[i, 0]), int(offsets[i, 1])
        img_scores = flat_scores[start:end]
        scores_list.append(img_scores)
        tp_list.append(np.asarray(row["is_tp"], dtype=np.int8))
        gt_idx = np.asarray(row["gt_matched_pred_idx"], dtype=np.int32)
        gt_s = np.full(len(gt_idx), -1.0, dtype=np.float64)
        valid = gt_idx >= 0
        if np.any(valid):
            gt_s[valid] = img_scores[gt_idx[valid]]
        gt_scores_list.append(gt_s)
    return scores_list, tp_list, gt_scores_list


def _compute_split_map(rows: list[dict]) -> float:
    per_cls: dict[int, tuple[list, list, int]] = {}
    for row in rows:
        for cid in row["gt_classes"]:
            entry = per_cls.setdefault(int(cid), ([], [], 0))
            per_cls[int(cid)] = (entry[0], entry[1], entry[2] + 1)
        for s, tp, cid in zip(row["scores"], row["is_tp"], row["class_ids"]):
            entry = per_cls.setdefault(int(cid), ([], [], 0))
            entry[0].append(float(s))
            entry[1].append(int(tp))
    converted = {
        cid: (np.asarray(s_l, dtype=np.float64), np.asarray(tp_l, dtype=np.float64), n_gt)
        for cid, (s_l, tp_l, n_gt) in per_cls.items()
    }
    return compute_map(converted)


_SAFETY_CRITICAL_IDS = frozenset({0, 1, 8, 9})  # pedestrian, rider, traffic light, traffic sign


def _subset_flat_safety(flat: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    out = {}
    for k, v in flat.items():
        if k == "_offsets":
            continue
        out[k] = v[mask]
    return out


def _filter_lists_safety(
    rows: list[dict],
    scores_list: list[np.ndarray],
    tp_list: list[np.ndarray],
    gt_scores_list: list[np.ndarray],
    safety_only: bool,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    det_cls_list = [np.asarray(r["class_ids"], dtype=np.int64) for r in rows]
    gt_cls_list = [np.asarray(r["gt_classes"], dtype=np.int64) for r in rows]
    if not safety_only:
        return scores_list, tp_list, gt_scores_list, det_cls_list, gt_cls_list
    out_s, out_tp, out_gt, out_dc, out_gc = [], [], [], [], []
    sc_ids = list(_SAFETY_CRITICAL_IDS)
    for s_arr, tp_arr, gt_arr, dc_arr, gc_arr in zip(
        scores_list, tp_list, gt_scores_list, det_cls_list, gt_cls_list
    ):
        det_mask = np.isin(dc_arr, sc_ids)
        gt_mask = np.isin(gc_arr, sc_ids)
        out_s.append(s_arr[det_mask])
        out_tp.append(tp_arr[det_mask])
        out_gt.append(gt_arr[gt_mask])
        out_dc.append(dc_arr[det_mask])
        out_gc.append(gc_arr[gt_mask])
    return out_s, out_tp, out_gt, out_dc, out_gc


def _filter_gt_and_classes(
    gt_scores_list: list[np.ndarray],
    gt_classes_list: list[np.ndarray],
    conditional: bool,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if not conditional:
        return (
            [np.asarray(g, dtype=np.float64) for g in gt_scores_list],
            [np.asarray(c, dtype=np.int64) for c in gt_classes_list],
        )
    out_s, out_c = [], []
    for g, c in zip(gt_scores_list, gt_classes_list):
        g_arr = np.asarray(g, dtype=np.float64)
        c_arr = np.asarray(c, dtype=np.int64)
        mask = g_arr >= 0.0
        out_s.append(g_arr[mask])
        out_c.append(c_arr[mask])
    return out_s, out_c


def _per_image_nll(
    rows: list[dict],
    flat_scores: np.ndarray,
    offsets: np.ndarray,
    safety_only: bool,
    eps: float = 1e-6,
) -> np.ndarray:
    sc_ids = list(_SAFETY_CRITICAL_IDS)
    vals: list[float] = []
    for i, row in enumerate(rows):
        start, end = int(offsets[i, 0]), int(offsets[i, 1])
        if end <= start:
            continue
        p = np.clip(np.asarray(flat_scores[start:end], dtype=np.float64), eps, 1.0 - eps)
        y = np.asarray(row["is_tp"], dtype=np.float64)
        if safety_only:
            mask = np.isin(np.asarray(row["class_ids"], dtype=np.int64), sc_ids)
            if not np.any(mask):
                continue
            p = p[mask]
            y = y[mask]
        vals.append(float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))
    return np.asarray(vals, dtype=np.float64)


def _compute_risk_curve(
    scores_list: list[np.ndarray],
    tp_list: list[np.ndarray],
    gt_list: list[np.ndarray],
    num_points: int = 25,
) -> dict[str, list[float]]:
    non_empty = [s for s in scores_list if len(s) > 0]
    if not non_empty:
        return {"thresholds": [], "fnr": [], "fdr": [], "fppi": []}
    all_s = np.concatenate(non_empty)
    qs = np.linspace(0.0, 0.99, num_points)
    taus = np.unique(np.quantile(all_s, qs))
    fnr_l, fdr_l, fppi_l = [], [], []
    for tau in taus:
        t = float(tau)
        fnrs = image_fnr_at_threshold(gt_list, t)
        fdrs = box_fdr_at_threshold(scores_list, tp_list, t)
        fppis = fppi_at_threshold(scores_list, tp_list, t)
        fnr_l.append(float(fnrs.mean()) if len(fnrs) > 0 else 0.0)
        fdr_l.append(float(fdrs.mean()) if len(fdrs) > 0 else 0.0)
        fppi_l.append(float(fppis.mean()) if len(fppis) > 0 else 0.0)
    return {
        "thresholds": [float(t) for t in taus],
        "fnr": fnr_l,
        "fdr": fdr_l,
        "fppi": fppi_l,
    }


def _compute_unconditional_recall(gt_raw_sub: list[np.ndarray]) -> tuple[float, float]:
    recs = [float(np.mean(g >= 0.0)) for g in gt_raw_sub if len(g) > 0]
    rec = float(np.mean(recs)) if recs else 0.0
    return rec, 1.0 - rec


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conditional_crc = args.crc_mode == "conditional"

    splits = (
        _generate_synthetic_suite(args.seed)
        if args.synthetic_demo
        else _load_cache_dir(Path(args.cache_dir))
    )

    # P0-1 fix: strictly split cal_clean into disjoint cal_fit (calibrators) and cal_crc (CRC).
    cal_rows = splits["cal_clean"]
    cal_fit_rows, cal_crc_rows = split_calibration_rows(cal_rows, fit_fraction=0.5, seed=args.seed)
    assert {r["image_id"] for r in cal_fit_rows}.isdisjoint({r["image_id"] for r in cal_crc_rows})

    cal_fit_flat = _flatten_split(cal_fit_rows)
    cal_crc_flat = _flatten_split(cal_crc_rows)
    cal_crc_quality_img = np.asarray([r["quality"] for r in cal_crc_rows], dtype=np.float64)

    calibrators = {name: cls().fit(cal_fit_flat) for name, cls in CALIBRATORS.items()}
    eval_splits = {k: v for k, v in splits.items() if k != "cal_clean"}

    calibration_summary: dict[str, dict] = {}
    conformal_summary: dict[str, dict] = {}
    id_plot_confs: dict[str, np.ndarray] = {}
    id_plot_tp = np.zeros(0)
    id_scale_bars: dict[str, dict] = {}

    crc_cal_name = "M6" if "M6" in calibrators else "M4"
    cal_crc_cal_scores = calibrators[crc_cal_name].predict(cal_crc_flat)
    cal_raw_list, cal_tp_list, cal_gt_raw_all = _split_scores_per_image(
        cal_crc_rows, cal_crc_flat["scores"], cal_crc_flat["_offsets"]
    )
    cal_scores_list, _, cal_gt_all = _split_scores_per_image(
        cal_crc_rows, cal_crc_cal_scores, cal_crc_flat["_offsets"]
    )
    _, _, cal_gt_raw_sub, _, _ = _filter_lists_safety(
        cal_crc_rows, cal_raw_list, cal_tp_list, cal_gt_raw_all, args.safety_critical_only
    )
    cal_scores_sub, _, cal_gt_sub, _, cal_gt_cls_sub = _filter_lists_safety(
        cal_crc_rows, cal_scores_list, cal_tp_list, cal_gt_all, args.safety_critical_only
    )
    cal_gt_raw = filter_detectable_gt(cal_gt_raw_sub, conditional=conditional_crc)
    cal_gt_cal, cal_gt_cls_cal = _filter_gt_and_classes(
        cal_gt_sub, cal_gt_cls_sub, conditional=conditional_crc
    )

    c0 = FixedThresholdSelector(target_coverage=1.0 - args.alpha).fit(cal_scores_sub)
    c1 = SplitConformalRiskController(alpha=args.alpha).fit(cal_gt_raw)
    c2 = SplitConformalRiskController(alpha=args.alpha).fit(cal_gt_cal)
    c4 = MondrianConformalRiskController(alpha=args.alpha).fit(cal_gt_cal, cal_gt_cls_cal)

    for split_name, rows in eval_splits.items():
        flat = _flatten_split(rows)
        if args.safety_critical_only and len(flat.get("class_ids", [])) > 0:
            sc_mask = np.isin(flat["class_ids"], list(_SAFETY_CRITICAL_IDS))
            eval_flat = _subset_flat_safety(flat, sc_mask)
        else:
            eval_flat = flat
        is_tp = eval_flat["is_tp"]
        scale_b = eval_flat["scale_bucket"]
        split_map = _compute_split_map(rows)

        cal_res = {
            "mAP50": split_map,
            "num_images": len(rows),
            "num_boxes": int(len(is_tp)),
            "calibrators": {},
        }
        m1_full_preds = None
        m6_full_preds = None
        for m_name, cal_model in calibrators.items():
            preds = cal_model.predict(eval_flat)
            cal_res["calibrators"][m_name] = {
                "d_ece": detection_ece(preds, is_tp, bins=10),
                "scale_2d_ece": scale_2d_detection_ece(preds, scale_b, is_tp, conf_bins=10),
                "brier": brier_score(preds, is_tp),
                "nll": binary_nll(preds, is_tp),
                "aurc": detection_aurc(preds, is_tp),
                "failure_auroc": failure_auroc(preds, is_tp),
                "by_scale": scale_stratified_metrics(preds, is_tp, scale_b),
            }
            if m_name == "M1":
                m1_full_preds = cal_model.predict(flat)
            elif m_name == crc_cal_name:
                m6_full_preds = cal_model.predict(flat)
            if split_name == "test_id_clear_day":
                id_plot_confs[m_name] = preds
                id_plot_tp = is_tp
                id_scale_bars[m_name] = cal_res["calibrators"][m_name]["by_scale"]

        if m1_full_preds is not None and m6_full_preds is not None:
            m1_img_nll = _per_image_nll(rows, m1_full_preds, flat["_offsets"], args.safety_critical_only)
            m6_img_nll = _per_image_nll(rows, m6_full_preds, flat["_offsets"], args.safety_critical_only)
            cal_res["paired_nll_m6_vs_m1"] = paired_image_bootstrap_ci(
                m1_img_nll, m6_img_nll, n_resamples=args.bootstrap_resamples, seed=args.seed
            )

        tgt_quality_img = np.asarray([r["quality"] for r in rows], dtype=np.float64)
        c3 = QualityWeightedCRC(alpha=args.alpha).fit(cal_gt_cal, cal_crc_quality_img, tgt_quality_img)

        cal_preds = m6_full_preds if m6_full_preds is not None else calibrators[crc_cal_name].predict(flat)
        raw_list, tp_list, gt_raw_list = _split_scores_per_image(rows, flat["scores"], flat["_offsets"])
        cal_list, _, gt_cal_list = _split_scores_per_image(rows, cal_preds, flat["_offsets"])
        raw_list_sub, tp_list_sub, gt_raw_sub, _, _ = _filter_lists_safety(
            rows, raw_list, tp_list, gt_raw_list, args.safety_critical_only
        )
        cal_list_sub, _, gt_cal_sub, det_cls_sub, gt_cls_sub = _filter_lists_safety(
            rows, cal_list, tp_list, gt_cal_list, args.safety_critical_only
        )
        rec_ceil, fnr_min = _compute_unconditional_recall(gt_raw_sub)
        cal_res["unconditional_recall_ceiling"] = rec_ceil
        cal_res["unconditional_fnr_min"] = fnr_min
        calibration_summary[split_name] = cal_res

        gt_raw_eval = filter_detectable_gt(gt_raw_sub, conditional=conditional_crc)
        gt_cal_eval, gt_cls_eval = _filter_gt_and_classes(
            gt_cal_sub, gt_cls_sub, conditional=conditional_crc
        )

        controllers = [
            ("C0_fixed_cov90", c0.threshold, cal_list_sub, gt_cal_eval, gt_cal_sub),
            ("C1_split_crc_raw", c1.threshold, raw_list_sub, gt_raw_eval, gt_raw_sub),
            (f"C2_split_crc_{crc_cal_name}", c2.threshold, cal_list_sub, gt_cal_eval, gt_cal_sub),
            ("C3_quality_weighted_crc", c3.threshold, cal_list_sub, gt_cal_eval, gt_cal_sub),
        ]
        ctrl_out = {}
        for ctrl_name, tau, s_list, gt_list, gt_uncond in controllers:
            fnrs = image_fnr_at_threshold(gt_list, tau)
            uncond_fnrs = image_fnr_at_threshold(gt_uncond, tau)
            ci = bootstrap_ci(fnrs, n_resamples=args.bootstrap_resamples, seed=args.seed)
            fdr_vals = box_fdr_at_threshold(s_list, tp_list_sub, tau)
            fppi_vals = fppi_at_threshold(s_list, tp_list_sub, tau)
            ctrl_out[ctrl_name] = {
                "threshold": float(tau),
                "fnr": ci["mean"],
                "fnr_ci_low": ci["low"],
                "fnr_ci_high": ci["high"],
                "unconditional_fnr": float(uncond_fnrs.mean()) if len(uncond_fnrs) > 0 else float("nan"),
                "fdr": float(fdr_vals.mean()) if len(fdr_vals) > 0 else 0.0,
                "fppi": float(fppi_vals.mean()) if len(fppi_vals) > 0 else 0.0,
                "coverage": retention_coverage_at_threshold(s_list, tau),
            }

        m_fnrs, m_fdrs, m_fppis, m_cov = c4.eval_metrics(
            cal_list_sub, tp_list_sub, det_cls_sub, gt_cal_eval, gt_cls_eval
        )
        m_uncond_fnrs, _, _, _ = c4.eval_metrics(
            cal_list_sub, tp_list_sub, det_cls_sub, gt_cal_sub, gt_cls_sub
        )
        m_ci = bootstrap_ci(m_fnrs, n_resamples=args.bootstrap_resamples, seed=args.seed)
        ctrl_out[f"C4_mondrian_crc_{crc_cal_name}"] = {
            "threshold": float(c4.global_threshold),
            "class_thresholds": {str(k): float(v) for k, v in sorted(c4.class_thresholds.items())},
            "fnr": m_ci["mean"],
            "fnr_ci_low": m_ci["low"],
            "fnr_ci_high": m_ci["high"],
            "unconditional_fnr": float(m_uncond_fnrs.mean()) if len(m_uncond_fnrs) > 0 else float("nan"),
            "fdr": float(m_fdrs.mean()) if len(m_fdrs) > 0 else 0.0,
            "fppi": float(m_fppis.mean()) if len(m_fppis) > 0 else 0.0,
            "coverage": float(m_cov),
        }

        if split_name in {"test_id_clear_day", "test_shift_night"}:
            ctrl_out["_risk_curve"] = {
                "raw": _compute_risk_curve(raw_list_sub, tp_list_sub, gt_raw_eval),
                "cal": _compute_risk_curve(cal_list_sub, tp_list_sub, gt_cal_eval),
            }
        conformal_summary[split_name] = ctrl_out

    summary = {
        "alpha": args.alpha,
        "crc_mode": args.crc_mode,
        "safety_critical_only": bool(args.safety_critical_only),
        "crc_calibrator": crc_cal_name,
        "ece_bins": 10,
        "cal_fit_images": len(cal_fit_rows),
        "cal_crc_images": len(cal_crc_rows),
        "cal_fit_scenes": len({scene_key(str(r["image_id"])) for r in cal_fit_rows}),
        "cal_crc_scenes": len({scene_key(str(r["image_id"])) for r in cal_crc_rows}),
        "synthetic_demo": bool(args.synthetic_demo),
        "calibration": calibration_summary,
        "conformal": conformal_summary,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    lines = [
        "# Benchmark Summary",
        "",
        f"Disjoint calibration split: `cal_fit={len(cal_fit_rows)}` images, `cal_crc={len(cal_crc_rows)}` images, `ece_bins=10`. Paired NLL CIs are image-averaged (box-unweighted).",
        "",
    ]
    lines.append("## Calibration (10-bin D-ECE / 2D-ECE / NLL / Ranking-AUROC)")
    lines.append("| Split | Calibrator | D-ECE | 2D-ECE | NLL | Ranking-AUROC |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for s_name, s_data in calibration_summary.items():
        for m_name, m_vals in s_data["calibrators"].items():
            lines.append(
                f"| {s_name} | {m_name} | {m_vals['d_ece']:.4f} | "
                f"{m_vals['scale_2d_ece']:.4f} | {m_vals['nll']:.4f} | {m_vals['failure_auroc']:.4f} |"
            )
    lines.append("")
    lines.append(
        f"## Conformal Risk Control (mode = {args.crc_mode}, target alpha = {args.alpha:.2f}, safety_only = {args.safety_critical_only})"
    )
    lines.append("| Split | Controller | Threshold | Realized FNR (95% CI) | Box FDR | FPPI | Retention Coverage |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for s_name, c_data in conformal_summary.items():
        for c_name, c_vals in c_data.items():
            if c_name.startswith("_"):
                continue
            lines.append(
                f"| {s_name} | {c_name} | {c_vals['threshold']:.3f} | "
                f"{c_vals['fnr']:.4f} [{c_vals['fnr_ci_low']:.4f}, {c_vals['fnr_ci_high']:.4f}] | "
                f"{c_vals['fdr']:.4f} | {c_vals['fppi']:.2f} | {c_vals['coverage']:.3f} |"
            )
    with open(out_dir / "tables.md", "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    if len(id_plot_tp) > 0:
        plot_reliability_diagram(
            id_plot_confs,
            id_plot_tp,
            "Calibration reliability (ID clear daytime)",
            out_dir / "reliability_id.png",
        )
        plot_scale_ece_bars(
            id_scale_bars,
            "Scale-stratified D-ECE (ID clear daytime)",
            out_dir / "scale_ece_id.png",
        )
    if conformal_summary:
        plot_conformal_risk_summary(
            {
                s: {k: v for k, v in d.items() if not k.startswith("_")}
                for s, d in conformal_summary.items()
            },
            args.alpha,
            out_dir / "conformal_risk.png",
        )
    print(f"Benchmark complete. Wrote summary.json, tables.md, and figures to {out_dir}")


if __name__ == "__main__":
    main()
