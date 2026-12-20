"""5-seed disjoint cal_fit/cal_crc split stability evaluation across all 4 detectors.

Reuses cached predictions without GPU inference to quantify split-seed variance
(mean, sample std ddof=1, min, max) for key calibration and conformal risk metrics.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.run_benchmark import (
    _filter_gt_and_classes,
    _flatten_split,
    _load_cache_dir,
    _per_image_nll,
    _split_scores_per_image,
)
from src.calibration import CALIBRATORS
from src.conformal import (
    MondrianConformalRiskController,
    QualityWeightedCRC,
    SplitConformalRiskController,
    box_fdr_at_threshold,
    filter_detectable_gt,
    fppi_at_threshold,
    image_fnr_at_threshold,
)
from src.data.splits import scene_key, split_calibration_rows
from src.metrics import (
    binary_nll,
    detection_ece,
    failure_auroc,
    scale_2d_detection_ece,
)

DETECTORS = ["yolo-world-s", "yolo-world-l", "grounding-dino-t", "yolo11s"]
DETECTOR_LABELS = {
    "yolo-world-s": "YOLO-World-S",
    "yolo-world-l": "YOLO-World-L",
    "grounding-dino-t": "Grounding DINO-T",
    "yolo11s": "YOLO11s (Closed)",
}
EVAL_DOMAINS = [
    "test_id_clear_day",
    "test_shift_night",
    "test_shift_rain",
    "test_shift_fog_snow",
    "all_dawn",
]
SHIFT_DOMAINS = [
    "test_shift_night",
    "test_shift_rain",
    "test_shift_fog_snow",
    "all_dawn",
]
CAL_KEYS = ["M1", "M_iso", "M_kuppers", "M3", "M6"]
CRC_EVAL_DOMAINS = ["test_id_clear_day", "test_shift_night", "test_shift_fog_snow"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-seed disjoint cal_fit/cal_crc split stability benchmark."
    )
    parser.add_argument("--caches-dir", type=str, default="caches")
    parser.add_argument("--out-dir", type=str, default="outputs/paper")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3])
    parser.add_argument("--alpha", type=float, default=0.10)
    return parser.parse_args()


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    ddof = 1 if len(arr) >= 2 else 0
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=ddof)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _evaluate_detector(
    det: str, cache_dir: Path, seeds: list[int], alpha: float
) -> dict:
    splits = _load_cache_dir(cache_dir)
    cal_rows = splits["cal_clean"]

    eval_flat = {dom: _flatten_split(splits[dom]) for dom in EVAL_DOMAINS}
    eval_quality = {
        dom: np.asarray([r["quality"] for r in splits[dom]], dtype=np.float64)
        for dom in EVAL_DOMAINS
    }
    eval_raw_lists = {}
    eval_tp_lists = {}
    eval_gt_raw_cond = {}
    eval_gt_raw_uncond = {}
    eval_det_cls = {}
    eval_gt_cls = {}
    for dom in CRC_EVAL_DOMAINS:
        rows = splits[dom]
        flat = eval_flat[dom]
        raw_l, tp_l, gt_raw_l = _split_scores_per_image(rows, flat["scores"], flat["_offsets"])
        eval_raw_lists[dom] = raw_l
        eval_tp_lists[dom] = tp_l
        eval_gt_raw_uncond[dom] = gt_raw_l
        eval_gt_raw_cond[dom] = filter_detectable_gt(gt_raw_l, conditional=True)
        eval_det_cls[dom] = [np.asarray(r["class_ids"], dtype=np.int64) for r in rows]
        eval_gt_cls[dom] = [np.asarray(r["gt_classes"], dtype=np.int64) for r in rows]

    per_seed_runs = []
    for seed in seeds:
        cal_fit_rows, cal_crc_rows = split_calibration_rows(cal_rows, fit_fraction=0.5, seed=seed)
        fit_ids = {str(r["image_id"]) for r in cal_fit_rows}
        crc_ids = {str(r["image_id"]) for r in cal_crc_rows}
        assert fit_ids.isdisjoint(crc_ids), f"Image overlap in {det} seed={seed}"
        fit_scenes = {scene_key(str(r["image_id"])) for r in cal_fit_rows}
        crc_scenes = {scene_key(str(r["image_id"])) for r in cal_crc_rows}
        assert fit_scenes.isdisjoint(crc_scenes), f"Scene overlap in {det} seed={seed}"

        cal_fit_flat = _flatten_split(cal_fit_rows)
        cal_crc_flat = _flatten_split(cal_crc_rows)
        cal_crc_q = np.asarray([r["quality"] for r in cal_crc_rows], dtype=np.float64)

        cal_models = {k: CALIBRATORS[k]().fit(cal_fit_flat) for k in CAL_KEYS}

        cal_metrics: dict[str, dict[str, float]] = {}
        id_preds = {}
        night_preds = {}
        for k in CAL_KEYS:
            m_model = cal_models[k]
            p_id = m_model.predict(eval_flat["test_id_clear_day"])
            y_id = eval_flat["test_id_clear_day"]["is_tp"]
            sb_id = eval_flat["test_id_clear_day"]["scale_bucket"]
            id_preds[k] = p_id

            shift_d_ece, shift_2d_ece, shift_nll, shift_auroc = [], [], [], []
            for dom in SHIFT_DOMAINS:
                p_dom = m_model.predict(eval_flat[dom])
                y_dom = eval_flat[dom]["is_tp"]
                sb_dom = eval_flat[dom]["scale_bucket"]
                if dom == "test_shift_night":
                    night_preds[k] = p_dom
                shift_d_ece.append(detection_ece(p_dom, y_dom, bins=10))
                shift_2d_ece.append(scale_2d_detection_ece(p_dom, sb_dom, y_dom, conf_bins=10))
                shift_nll.append(binary_nll(p_dom, y_dom))
                shift_auroc.append(failure_auroc(p_dom, y_dom))

            cal_metrics[k] = {
                "id_d_ece": float(detection_ece(p_id, y_id, bins=10)),
                "id_2d_ece": float(scale_2d_detection_ece(p_id, sb_id, y_id, conf_bins=10)),
                "id_nll": float(binary_nll(p_id, y_id)),
                "id_auroc": float(failure_auroc(p_id, y_id)),
                "shift_d_ece": float(np.mean(shift_d_ece)),
                "shift_2d_ece": float(np.mean(shift_2d_ece)),
                "shift_nll": float(np.mean(shift_nll)),
                "shift_auroc": float(np.mean(shift_auroc)),
            }

        m1_id_img = _per_image_nll(
            splits["test_id_clear_day"], id_preds["M1"], eval_flat["test_id_clear_day"]["_offsets"], False
        )
        m6_id_img = _per_image_nll(
            splits["test_id_clear_day"], id_preds["M6"], eval_flat["test_id_clear_day"]["_offsets"], False
        )
        m1_night_img = _per_image_nll(
            splits["test_shift_night"], night_preds["M1"], eval_flat["test_shift_night"]["_offsets"], False
        )
        m6_night_img = _per_image_nll(
            splits["test_shift_night"], night_preds["M6"], eval_flat["test_shift_night"]["_offsets"], False
        )
        delta_nll_id = float(np.mean(m6_id_img - m1_id_img))
        delta_nll_night = float(np.mean(m6_night_img - m1_night_img))

        # Conformal risk controllers (conditional mode)
        cal_crc_m6 = cal_models["M6"].predict(cal_crc_flat)
        _, _, cal_gt_raw_all = _split_scores_per_image(
            cal_crc_rows, cal_crc_flat["scores"], cal_crc_flat["_offsets"]
        )
        _, _, cal_gt_m6_all = _split_scores_per_image(
            cal_crc_rows, cal_crc_m6, cal_crc_flat["_offsets"]
        )
        cal_gt_cls_all = [np.asarray(r["gt_classes"], dtype=np.int64) for r in cal_crc_rows]

        cal_gt_raw = filter_detectable_gt(cal_gt_raw_all, conditional=True)
        cal_gt_m6, cal_gt_cls_m6 = _filter_gt_and_classes(
            cal_gt_m6_all, cal_gt_cls_all, conditional=True
        )

        c1 = SplitConformalRiskController(alpha=alpha).fit(cal_gt_raw)
        c2 = SplitConformalRiskController(alpha=alpha).fit(cal_gt_m6)
        c4 = MondrianConformalRiskController(alpha=alpha).fit(cal_gt_m6, cal_gt_cls_m6)

        crc_metrics: dict[str, dict[str, dict[str, float]]] = {}
        for dom in CRC_EVAL_DOMAINS:
            rows = splits[dom]
            flat = eval_flat[dom]
            m6_p = id_preds["M6"] if dom == "test_id_clear_day" else (
                night_preds["M6"] if dom == "test_shift_night" else cal_models["M6"].predict(flat)
            )
            cal_l, _, gt_cal_uncond = _split_scores_per_image(rows, m6_p, flat["_offsets"])
            gt_cal_cond, gt_cls_cond = _filter_gt_and_classes(
                gt_cal_uncond, eval_gt_cls[dom], conditional=True
            )
            c3 = QualityWeightedCRC(alpha=alpha).fit(cal_gt_m6, cal_crc_q, eval_quality[dom])

            dom_out: dict[str, dict[str, float]] = {}
            for cname, tau, s_l, gt_c, gt_u in [
                ("C1", c1.threshold, eval_raw_lists[dom], eval_gt_raw_cond[dom], eval_gt_raw_uncond[dom]),
                ("C2", c2.threshold, cal_l, gt_cal_cond, gt_cal_uncond),
                ("C3", c3.threshold, cal_l, gt_cal_cond, gt_cal_uncond),
            ]:
                fnrs = image_fnr_at_threshold(gt_c, tau)
                ufnrs = image_fnr_at_threshold(gt_u, tau)
                fdrs = box_fdr_at_threshold(s_l, eval_tp_lists[dom], tau)
                fppis = fppi_at_threshold(s_l, eval_tp_lists[dom], tau)
                dom_out[cname] = {
                    "threshold": float(tau),
                    "fnr": float(fnrs.mean()),
                    "unconditional_fnr": float(ufnrs.mean()),
                    "fdr": float(fdrs.mean()),
                    "fppi": float(fppis.mean()),
                }

            m_fnrs, m_fdrs, m_fppis, _ = c4.eval_metrics(
                cal_l, eval_tp_lists[dom], eval_det_cls[dom], gt_cal_cond, gt_cls_cond
            )
            m_ufnrs, _, _, _ = c4.eval_metrics(
                cal_l, eval_tp_lists[dom], eval_det_cls[dom], gt_cal_uncond, eval_gt_cls[dom]
            )
            dom_out["C4"] = {
                "threshold": float(c4.global_threshold),
                "fnr": float(m_fnrs.mean()),
                "unconditional_fnr": float(m_ufnrs.mean()),
                "fdr": float(m_fdrs.mean()),
                "fppi": float(m_fppis.mean()),
            }
            crc_metrics[dom] = dom_out

        per_seed_runs.append(
            {
                "seed": seed,
                "cal_fit_images": len(cal_fit_rows),
                "cal_crc_images": len(cal_crc_rows),
                "cal_fit_scenes": len(fit_scenes),
                "cal_crc_scenes": len(crc_scenes),
                "calibration": cal_metrics,
                "delta_nll_m6_vs_m1_id": delta_nll_id,
                "delta_nll_m6_vs_m1_night": delta_nll_night,
                "conformal": crc_metrics,
            }
        )

    # Aggregate across seeds
    cal_agg: dict[str, dict[str, dict[str, float]]] = {}
    for k in CAL_KEYS:
        cal_agg[k] = {}
        for metric in (
            "id_d_ece",
            "id_2d_ece",
            "id_nll",
            "id_auroc",
            "shift_d_ece",
            "shift_2d_ece",
            "shift_nll",
            "shift_auroc",
        ):
            cal_agg[k][metric] = _stats([r["calibration"][k][metric] for r in per_seed_runs])

    crc_agg: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for dom in CRC_EVAL_DOMAINS:
        crc_agg[dom] = {}
        for cname in ("C1", "C2", "C3", "C4"):
            crc_agg[dom][cname] = {}
            for metric in ("threshold", "fnr", "unconditional_fnr", "fdr", "fppi"):
                crc_agg[dom][cname][metric] = _stats(
                    [r["conformal"][dom][cname][metric] for r in per_seed_runs]
                )

    id_deltas = [r["delta_nll_m6_vs_m1_id"] for r in per_seed_runs]
    night_deltas = [r["delta_nll_m6_vs_m1_night"] for r in per_seed_runs]
    night_c3_fnrs = [r["conformal"]["test_shift_night"]["C3"]["fnr"] for r in per_seed_runs]

    return {
        "calibration": cal_agg,
        "paired_delta_nll": {
            "id": _stats(id_deltas),
            "night": _stats(night_deltas),
            "id_neg_count": int(sum(1 for x in id_deltas if x < 0.0)),
            "night_neg_count": int(sum(1 for x in night_deltas if x < 0.0)),
            "n_seeds": len(seeds),
        },
        "night_c3_below_alpha_count": int(sum(1 for x in night_c3_fnrs if x <= alpha)),
        "conformal": crc_agg,
        "runs": per_seed_runs,
    }


def _fmt_ms(stat: dict[str, float], digits: int = 4) -> str:
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"


def _build_markdown(results: dict) -> str:
    seeds = results["seeds"]
    alpha = float(results["alpha"])
    n_seeds = len(seeds)
    lines = [
        f"# Cautious-OVD: {n_seeds}-Seed Disjoint Calibration Split Stability",
        "",
        f"Seeds: `{seeds}` (disjoint `cal_fit / cal_crc` scene-key-grouped 50/50 splits of `cal_clean`; "
        f"all spreads report **mean ± sample std (`ddof=1`)**; target conditional FNR budget `alpha = {alpha:.2f}`).",
        "",
        "## 1. Calibration Stability (ID Clear & Mean 4-Shift)",
        "| Detector | Cal | ID D-ECE | ID 2D-ECE | ID NLL | Shift D-ECE | Shift 2D-ECE | Shift NLL | Shift AUROC |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for det in DETECTORS:
        d_res = results["detectors"][det]
        for k in CAL_KEYS:
            c = d_res["calibration"][k]
            lines.append(
                f"| {DETECTOR_LABELS[det]} | {k} | "
                f"{_fmt_ms(c['id_d_ece'])} | {_fmt_ms(c['id_2d_ece'])} | {_fmt_ms(c['id_nll'])} | "
                f"{_fmt_ms(c['shift_d_ece'])} | {_fmt_ms(c['shift_2d_ece'])} | "
                f"{_fmt_ms(c['shift_nll'])} | {_fmt_ms(c['shift_auroc'])} |"
            )

    lines.extend([
        "",
        "## 2. Paired Image-Averaged ΔNLL (M6 − M1) Consistency Across Seeds",
        "| Detector | ID ΔNLL (mean ± std) | ID ΔNLL < 0 | Night ΔNLL (mean ± std) | Night ΔNLL < 0 |",
        "| --- | :---: | :---: | :---: | :---: |",
    ])
    for det in DETECTORS:
        dn = results["detectors"][det]["paired_delta_nll"]
        lines.append(
            f"| {DETECTOR_LABELS[det]} | {dn['id']['mean']:+.4f} ± {dn['id']['std']:.4f} | "
            f"{dn['id_neg_count']}/{dn['n_seeds']} | "
            f"{dn['night']['mean']:+.4f} ± {dn['night']['std']:.4f} | "
            f"{dn['night_neg_count']}/{dn['n_seeds']} |"
        )

    lines.extend([
        "",
        f"## 3. Conformal Risk Control Stability (alpha = {alpha:.2f})",
        "| Detector | Domain | Ctrl | Tau | Cond. FNR | Uncond. FNR | Box FDR | FPPI |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |",
    ])
    dom_labels = {
        "test_id_clear_day": "ID Clear",
        "test_shift_night": "Night",
        "test_shift_fog_snow": "Fog/Snow",
    }
    for det in DETECTORS:
        c_res = results["detectors"][det]["conformal"]
        for dom in CRC_EVAL_DOMAINS:
            for cname in ("C1", "C2", "C3", "C4"):
                cm = c_res[dom][cname]
                lines.append(
                    f"| {DETECTOR_LABELS[det]} | {dom_labels[dom]} | {cname} | "
                    f"{_fmt_ms(cm['threshold'], 3)} | {_fmt_ms(cm['fnr'])} | "
                    f"{_fmt_ms(cm['unconditional_fnr'])} | {_fmt_ms(cm['fdr'])} | "
                    f"{_fmt_ms(cm['fppi'], 2)} |"
                )

    lines.extend([
        "",
        "## 4. Night C3 (QW-CRC, transductive) Consistency",
    ])
    for det in DETECTORS:
        cnt = results["detectors"][det]["night_c3_below_alpha_count"]
        c3n = results["detectors"][det]["conformal"]["test_shift_night"]["C3"]["fnr"]
        lines.append(
            f"- **{DETECTOR_LABELS[det]}**: `{cnt}/{n_seeds}` seeds with Night conditional FNR `<= {alpha:.2f}` "
            f"(mean `{c3n['mean']:.4f} ± {c3n['std']:.4f}`, range `[{c3n['min']:.4f}, {c3n['max']:.4f}]`)."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    caches_dir = Path(args.caches_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    det_results = {}
    for det in DETECTORS:
        print(f"[multiseed] Running {det} across seeds={args.seeds} ...", flush=True)
        det_results[det] = _evaluate_detector(det, caches_dir / det, args.seeds, args.alpha)

    payload = {
        "seeds": args.seeds,
        "alpha": args.alpha,
        "std_ddof": 1 if len(args.seeds) >= 2 else 0,
        "detectors": det_results,
    }
    json_path = out_dir / "multiseed_stability.json"
    md_path = out_dir / "multiseed_stability.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(payload), encoding="utf-8")
    print(f"Saved {json_path} and {md_path}")


if __name__ == "__main__":
    main()
