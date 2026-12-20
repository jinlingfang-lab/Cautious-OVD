"""Aggregate 4-detector benchmark summaries into paper tables (MD + LaTeX) and figures.

Reads outputs/<detector>/summary.json and outputs_safety/<detector>/summary.json,
writing paper_tables.md, paper_tables.tex, and 300-DPI figures to outputs/paper/.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

DETECTORS = ["yolo-world-s", "yolo-world-l", "grounding-dino-t", "yolo11s"]
DETECTOR_LABELS = {
    "yolo-world-s": "YOLO-World-S",
    "yolo-world-l": "YOLO-World-L",
    "grounding-dino-t": "Grounding DINO-T",
    "yolo11s": "YOLO11s (Closed)",
}
DOMAINS = [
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
BDD_SHIFT_DOMAINS = [
    "test_shift_night",
    "test_shift_rain",
    "test_shift_fog_snow",
]
DOMAIN_LABELS = {
    "test_id_clear_day": "ID Clear",
    "test_shift_night": "Night",
    "test_shift_rain": "Rain",
    "test_shift_fog_snow": "Fog/Snow",
    "all_dawn": "DAWN",
}
CALIBRATOR_ORDER = ["M0", "M1", "M_iso", "M_kuppers", "M2", "M3", "M4", "M5", "M6"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate 4-detector benchmark results for paper.")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--safety-dir", type=str, default="outputs_safety")
    parser.add_argument("--out-dir", type=str, default="outputs/paper")
    parser.add_argument(
        "--multiseed-json",
        type=str,
        default=None,
        help="Optional path to multiseed_stability.json (auto-detects <out-dir>/multiseed_stability.json).",
    )
    return parser.parse_args()


def _load_summaries(base_dir: Path) -> dict[str, dict]:
    loaded: dict[str, dict] = {}
    for det in DETECTORS:
        p = base_dir / det / "summary.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing summary.json: {p}")
        loaded[det] = json.loads(p.read_text(encoding="utf-8"))
    return loaded


def _find_ctrl_key(ctrl_dict: dict[str, dict], prefix: str) -> str:
    for key in ctrl_dict:
        if key.startswith(prefix):
            return key
    raise KeyError(f"No controller starting with '{prefix}' in {list(ctrl_dict.keys())}")


def _mean_metric(summary: dict, domains: list[str], model_key: str, metric: str) -> float:
    vals = [float(summary["calibration"][d]["calibrators"][model_key][metric]) for d in domains]
    return float(np.mean(vals))


def _mean_conformal(summary: dict, domains: list[str], ctrl_prefix: str, metric: str) -> float:
    vals = []
    for d in domains:
        cdict = summary["conformal"][d]
        ckey = _find_ctrl_key(cdict, ctrl_prefix)
        vals.append(float(cdict[ckey][metric]))
    return float(np.mean(vals))


def _tex_escape(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _fmt_ms(stat: dict[str, float], digits: int = 4) -> str:
    return f"{stat['mean']:.{digits}f}±{stat['std']:.{digits}f}"


def _build_multiseed_markdown(ms_data: dict) -> str:
    seeds = ms_data["seeds"]
    lines = [
        "",
        f"### Table 2c: {len(seeds)}-Seed Disjoint Calibration Split Stability (mean ± sample std `ddof=1`, seeds `{seeds}`)",
        "> Note: Disjoint scene-key-grouped 50/50 `cal_fit / cal_crc` splits across `cal_clean`. `ΔNLL < 0` counts seeds where paired image-averaged `M6 − M1 < 0`.",
        "",
        "| Detector | ID 2D-ECE (M1 / M_kuppers / M3 / M6) | ID NLL (M1 / M_kuppers / M6) | Shift AUROC (M1 / M_kuppers / M6) | ID C2 FPPI | Night C2 FNR | Night C3 FNR / FPPI | ΔNLL<0 (ID/Night) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for det in DETECTORS:
        d = ms_data["detectors"][det]
        cal = d["calibration"]
        id_c2 = d["conformal"]["test_id_clear_day"]["C2"]
        ni_c2 = d["conformal"]["test_shift_night"]["C2"]
        ni_c3 = d["conformal"]["test_shift_night"]["C3"]
        dn = d["paired_delta_nll"]
        lines.append(
            f"| {DETECTOR_LABELS[det]} | "
            f"{_fmt_ms(cal['M1']['id_2d_ece'])} / {_fmt_ms(cal['M_kuppers']['id_2d_ece'])} / {_fmt_ms(cal['M3']['id_2d_ece'])} / {_fmt_ms(cal['M6']['id_2d_ece'])} | "
            f"{_fmt_ms(cal['M1']['id_nll'])} / {_fmt_ms(cal['M_kuppers']['id_nll'])} / {_fmt_ms(cal['M6']['id_nll'])} | "
            f"{_fmt_ms(cal['M1']['shift_auroc'])} / {_fmt_ms(cal['M_kuppers']['shift_auroc'])} / {_fmt_ms(cal['M6']['shift_auroc'])} | "
            f"{_fmt_ms(id_c2['fppi'], 2)} | {_fmt_ms(ni_c2['fnr'])} | "
            f"{_fmt_ms(ni_c3['fnr'])} / {_fmt_ms(ni_c3['fppi'], 2)} | "
            f"{dn['id_neg_count']}/{dn['n_seeds']} / {dn['night_neg_count']}/{dn['n_seeds']} |"
        )
    return "\n".join(lines)


def _build_multiseed_latex(ms_data: dict) -> str:
    seeds = ms_data["seeds"]
    seed_str = ", ".join(str(s) for s in seeds)
    lines = [
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        f"\\caption{{{len(seeds)}-seed disjoint calibration split stability (mean $\\pm$ sample std, $\\mathrm{{ddof}}=1$; scene-key-grouped seeds $\\{{{seed_str}\\}}$).}}",
        "\\label{tab:multiseed}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Detector & ID 2D-ECE (M1/M\\_kup./M3/M6) & ID NLL (M1/M\\_kup./M6) & Shift AUROC (M1/M\\_kup./M6) & ID C2 FPPI & Night C2 FNR & Night C3 (FNR/FPPI) & $\\Delta$NLL$<$0 (ID/N) \\\\",
        "\\midrule",
    ]
    for det in DETECTORS:
        d = ms_data["detectors"][det]
        cal = d["calibration"]
        id_c2 = d["conformal"]["test_id_clear_day"]["C2"]
        ni_c2 = d["conformal"]["test_shift_night"]["C2"]
        ni_c3 = d["conformal"]["test_shift_night"]["C3"]
        dn = d["paired_delta_nll"]

        def _pm(stat: dict[str, float], dg: int = 4) -> str:
            return f"{stat['mean']:.{dg}f}$\\pm${stat['std']:.{dg}f}"

        lines.append(
            f"{_tex_escape(DETECTOR_LABELS[det])} & "
            f"{_pm(cal['M1']['id_2d_ece'])}/{_pm(cal['M_kuppers']['id_2d_ece'])}/{_pm(cal['M3']['id_2d_ece'])}/{_pm(cal['M6']['id_2d_ece'])} & "
            f"{_pm(cal['M1']['id_nll'])}/{_pm(cal['M_kuppers']['id_nll'])}/{_pm(cal['M6']['id_nll'])} & "
            f"{_pm(cal['M1']['shift_auroc'])}/{_pm(cal['M_kuppers']['shift_auroc'])}/{_pm(cal['M6']['shift_auroc'])} & "
            f"{_pm(id_c2['fppi'], 2)} & {_pm(ni_c2['fnr'])} & "
            f"{_pm(ni_c3['fnr'])}/{_pm(ni_c3['fppi'], 2)} & "
            f"{dn['id_neg_count']}/{dn['n_seeds']} / {dn['night_neg_count']}/{dn['n_seeds']} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def _build_markdown(
    all_data: dict[str, dict],
    safety_data: dict[str, dict],
    ms_data: dict | None = None,
) -> str:
    sample = next(iter(all_data.values()))
    alpha = float(sample["alpha"])
    cal_fit_n = int(sample.get("cal_fit_images", 0))
    cal_crc_n = int(sample.get("cal_crc_images", 0))
    ece_bins = int(sample.get("ece_bins", 10))
    lines: list[str] = [
        "# Cautious-OVD: 4-Detector Paper Tables (Post-Audit Disjoint Split)",
        "",
        f"Disjoint calibration split: `cal_fit={cal_fit_n}` images (calibrators), `cal_crc={cal_crc_n}` images (CRC thresholds/weights). "
        f"All `D-ECE` and `2D-ECE` use equal **`{ece_bins}` confidence bins**. "
        f"Target post-proposal conditional FNR budget: `alpha = {alpha:.2f}` (among detector-matched GT objects; see Table 3b for unconditional recall ceilings). "
        "`Ranking-AUROC` measures TP-vs-FP discrimination (invariant to monotonic 1D scaling such as `M0 -> M1`).",
        "",
        "## Table 1: Cross-Detector Detection & Calibration Shift Summary",
        "| Detector | Domain | mAP@50 | M0 (D-ECE / 2D-ECE / AUROC) | M1 (D-ECE / 2D-ECE / AUROC) | M_iso (D-ECE / 2D-ECE / NLL) | M_kuppers (D-ECE / 2D-ECE / NLL / AUROC) | M6 (D-ECE / 2D-ECE / NLL / AUROC) |",
        "| --- | --- | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for det in DETECTORS:
        s = all_data[det]
        for dom in DOMAINS:
            d_obj = s["calibration"][dom]
            m0 = d_obj["calibrators"]["M0"]
            m1 = d_obj["calibrators"]["M1"]
            mi = d_obj["calibrators"]["M_iso"]
            mk = d_obj["calibrators"]["M_kuppers"]
            m6 = d_obj["calibrators"]["M6"]
            lines.append(
                f"| {DETECTOR_LABELS[det]} | {DOMAIN_LABELS[dom]} | {d_obj['mAP50']:.4f} | "
                f"{m0['d_ece']:.4f} / {m0['scale_2d_ece']:.4f} / {m0['failure_auroc']:.4f} | "
                f"{m1['d_ece']:.4f} / {m1['scale_2d_ece']:.4f} / {m1['failure_auroc']:.4f} | "
                f"{mi['d_ece']:.4f} / {mi['scale_2d_ece']:.4f} / {mi['nll']:.4f} | "
                f"{mk['d_ece']:.4f} / {mk['scale_2d_ece']:.4f} / {mk['nll']:.4f} / {mk['failure_auroc']:.4f} | "
                f"{m6['d_ece']:.4f} / {m6['scale_2d_ece']:.4f} / {m6['nll']:.4f} / {m6['failure_auroc']:.4f} |"
            )

    lines.extend([
        "",
        "## Table 2: Calibration Ablation Ladder (M0–M6 + M_iso + M_kuppers, equal 10-bin ECE)",
        "> Note: `M_kuppers` implements the independent logistic calibration of Küppers et al. (CVPRW 2020, Eq. 5 of [3]) on `[logit(s), cx, cy, w, h]` (normalized by image width/height, identical `l2=1e-4` solver).",
        "",
        "| Detector | Cal | ID D-ECE | ID 2D-ECE | ID NLL | ID AUROC | Shift D-ECE | Shift 2D-ECE | Shift NLL | Shift AUROC | ID S / M / L ECE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for det in DETECTORS:
        s = all_data[det]
        for cal in CALIBRATOR_ORDER:
            id_c = s["calibration"]["test_id_clear_day"]["calibrators"][cal]
            bs = id_c["by_scale"]
            lines.append(
                f"| {DETECTOR_LABELS[det]} | {cal} | "
                f"{id_c['d_ece']:.4f} | {id_c['scale_2d_ece']:.4f} | {id_c['nll']:.4f} | {id_c['failure_auroc']:.4f} | "
                f"{_mean_metric(s, SHIFT_DOMAINS, cal, 'd_ece'):.4f} | "
                f"{_mean_metric(s, SHIFT_DOMAINS, cal, 'scale_2d_ece'):.4f} | "
                f"{_mean_metric(s, SHIFT_DOMAINS, cal, 'nll'):.4f} | "
                f"{_mean_metric(s, SHIFT_DOMAINS, cal, 'failure_auroc'):.4f} | "
                f"{bs['small']['ece']:.4f} / {bs['medium']['ece']:.4f} / {bs['large']['ece']:.4f} |"
            )

    lines.extend([
        "",
        "### Table 2b: Paired Image-Level Bootstrap ΔNLL (M6 − M1; image-averaged, box-unweighted; negative favors M6)",
        "> Note: Table 2 reports box-pooled NLL; Table 2b averages per-image NLL across matched images (bootstrap resamples images only, excluding calibrator training variance).",
        "",
        "| Detector | Domain | ΔNLL Mean [95% CI] |",
        "| --- | --- | :---: |",
    ])
    for det in DETECTORS:
        s = all_data[det]
        for dom in ["test_id_clear_day", "test_shift_night", "all_dawn"]:
            ci = s["calibration"][dom].get("paired_nll_m6_vs_m1")
            if ci:
                lines.append(
                    f"| {DETECTOR_LABELS[det]} | {DOMAIN_LABELS[dom]} | "
                    f"{ci['mean']:+.4f} [{ci['low']:+.4f}, {ci['high']:+.4f}] |"
                )

    lines.extend([
        "",
        f"## Table 3: Post-Proposal Conditional Conformal Risk Control (alpha = {alpha:.2f})",
        "> Note: `C0` applies a 90% retention-coverage threshold on **M6-calibrated scores**. "
        "`C3 (QW-CRC)` is **transductive** (estimates density-ratio weights from bulk unlabeled target-domain quality features). "
        "`C4` applies class-conditional Mondrian Split CRC on M6 scores. Compare FPPI **within each detector only** (`Grounding DINO-T` has `max_det=300` candidates/image). "
        "`*` marks a degenerate near-zero operating point (`tau < 5e-4`, displayed as `0.000`; on `Grounding DINO-T`, `C0` uses `tau = 0.00017` near the 300-box candidate cap with `FPPI 185–258`, `FDR 0.94–0.97`).",
        "",
        "| Detector | Domain | Controller | Tau | FNR [95% CI] | Box FDR | FPPI | Coverage |",
        "| --- | --- | --- | ---: | :---: | ---: | ---: | ---: |",
    ])
    ctrl_specs = [
        ("C0_", "C0 Fixed-90% (M6)"),
        ("C1_", "C1 Split-CRC (Raw)"),
        ("C2_", "C2 Split-CRC (M6)"),
        ("C3_", "C3 QW-CRC (M6, trans.)"),
        ("C4_", "C4 Mondrian-CRC (M6)"),
    ]
    for det in DETECTORS:
        s = all_data[det]
        for dom in DOMAINS:
            cdict = s["conformal"][dom]
            for prefix, label in ctrl_specs:
                ck = _find_ctrl_key(cdict, prefix)
                cv = cdict[ck]
                flag = "*" if float(cv["threshold"]) < 5e-4 else ""
                lines.append(
                    f"| {DETECTOR_LABELS[det]} | {DOMAIN_LABELS[dom]} | {label} | {cv['threshold']:.3f} | "
                    f"{cv['fnr']:.4f}{flag} [{cv['fnr_ci_low']:.4f}, {cv['fnr_ci_high']:.4f}] | "
                    f"{cv['fdr']:.4f} | {cv['fppi']:.2f} | {cv['coverage']:.3f} |"
                )

    lines.extend([
        "",
        "### Table 3b: Unconditional Zero-Retrain Detector Recall Ceiling & Total Missed-Object Rate (Unconditional FNR; image-averaged, box-unweighted)",
        "> Note: Recall ceiling, FNR_min, and unconditional FNR are image-averaged, box-unweighted across images with >=1 GT object (matching Table 3 conditional FNR aggregation).",
        "",
        "| Detector | Domain | Images | Recall Ceiling (τ→0) | Uncond. FNR_min | Uncond. FNR (C0 / C1 / C2 / C3 / C4) |",
        "| --- | --- | ---: | ---: | ---: | :---: |",
    ])
    for det in DETECTORS:
        s = all_data[det]
        for dom in DOMAINS:
            d_obj = s["calibration"][dom]
            cdict = s["conformal"][dom]
            uf = [
                float(cdict[_find_ctrl_key(cdict, p)].get("unconditional_fnr", float("nan")))
                for p in ("C0_", "C1_", "C2_", "C3_", "C4_")
            ]
            lines.append(
                f"| {DETECTOR_LABELS[det]} | {DOMAIN_LABELS[dom]} | {d_obj.get('num_images', 0)} | "
                f"{d_obj.get('unconditional_recall_ceiling', float('nan')):.4f} | "
                f"{d_obj.get('unconditional_fnr_min', float('nan')):.4f} | "
                f"{uf[0]:.4f} / {uf[1]:.4f} / {uf[2]:.4f} / {uf[3]:.4f} / {uf[4]:.4f} |"
            )

    lines.extend([
        "",
        "## Table 4: Safety-Critical Classes (pedestrian, rider, traffic light, traffic sign)",
        "> Note: `BDD Mean-Shift` averages `Night`, `Rain`, and `Fog/Snow` (all 4 classes present). "
        "`DAWN` is reported separately because its annotations contain **`pedestrian` only** (0 `rider`/`traffic light`/`traffic sign` GT boxes). "
        "`*` marks a degenerate keep-all operating point (`tau = 0.000`, `coverage = 1.000`) under target `alpha = 0.10`.",
        "",
        "| Detector | Split | M0 (2D-ECE / AUROC) | M1 (2D-ECE / AUROC) | M6 (2D-ECE / AUROC) | C1 (FNR / FDR / FPPI) | C2 (FNR / FDR / FPPI) | C3 (FNR / FDR / FPPI) |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for det in DETECTORS:
        sd = safety_data[det]
        for split_label, dom_list in [
            ("ID Clear", ["test_id_clear_day"]),
            ("Night", ["test_shift_night"]),
            ("BDD Mean-Shift", BDD_SHIFT_DOMAINS),
            ("DAWN (ped. only)", ["all_dawn"]),
        ]:
            m0_2d = _mean_metric(sd, dom_list, "M0", "scale_2d_ece")
            m0_au = _mean_metric(sd, dom_list, "M0", "failure_auroc")
            m1_2d = _mean_metric(sd, dom_list, "M1", "scale_2d_ece")
            m1_au = _mean_metric(sd, dom_list, "M1", "failure_auroc")
            m6_2d = _mean_metric(sd, dom_list, "M6", "scale_2d_ece")
            m6_au = _mean_metric(sd, dom_list, "M6", "failure_auroc")
            c1_str = (
                f"{_mean_conformal(sd, dom_list, 'C1_', 'fnr'):.4f} / "
                f"{_mean_conformal(sd, dom_list, 'C1_', 'fdr'):.4f} / "
                f"{_mean_conformal(sd, dom_list, 'C1_', 'fppi'):.2f}"
            )
            c2_str = (
                f"{_mean_conformal(sd, dom_list, 'C2_', 'fnr'):.4f} / "
                f"{_mean_conformal(sd, dom_list, 'C2_', 'fdr'):.4f} / "
                f"{_mean_conformal(sd, dom_list, 'C2_', 'fppi'):.2f}"
            )
            c3_tau_zero = any(
                float(sd["conformal"][d][_find_ctrl_key(sd["conformal"][d], "C3_")]["threshold"]) <= 1e-6
                for d in dom_list
            )
            c3_flag = "*" if c3_tau_zero else ""
            c3_str = (
                f"{_mean_conformal(sd, dom_list, 'C3_', 'fnr'):.4f}{c3_flag} / "
                f"{_mean_conformal(sd, dom_list, 'C3_', 'fdr'):.4f} / "
                f"{_mean_conformal(sd, dom_list, 'C3_', 'fppi'):.2f}"
            )
            lines.append(
                f"| {DETECTOR_LABELS[det]} | {split_label} | "
                f"{m0_2d:.4f} / {m0_au:.4f} | {m1_2d:.4f} / {m1_au:.4f} | {m6_2d:.4f} / {m6_au:.4f} | "
                f"{c1_str} | {c2_str} | {c3_str} |"
            )

    if ms_data is not None:
        lines.append(_build_multiseed_markdown(ms_data))

    return "\n".join(lines) + "\n"


def _build_latex(
    all_data: dict[str, dict],
    safety_data: dict[str, dict],
    ms_data: dict | None = None,
) -> str:
    sample = next(iter(all_data.values()))
    alpha = float(sample["alpha"])
    ece_bins = int(sample.get("ece_bins", 10))
    t: list[str] = [
        "% Auto-generated by scripts/aggregate_tables.py — requires \\usepackage{booktabs}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Cross-detector $\\mathrm{{mAP}}_{{50}}$ and equal {ece_bins}-bin calibration under ID and adverse-weather shift (disjoint cal\\_fit / cal\\_crc split).}}",
        "\\label{tab:main_shift}",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Detector & Domain & mAP@50 & M0 (D-ECE/2D/AUROC) & M1 (D-ECE/2D/AUROC) & M\\_iso (D-ECE/2D/NLL) & M\\_kuppers (D-ECE/2D/NLL/AUROC) & M6 (D-ECE/2D/NLL/AUROC) \\\\",
        "\\midrule",
    ]
    for d_idx, det in enumerate(DETECTORS):
        s = all_data[det]
        for dom in DOMAINS:
            d_obj = s["calibration"][dom]
            m0 = d_obj["calibrators"]["M0"]
            m1 = d_obj["calibrators"]["M1"]
            mi = d_obj["calibrators"]["M_iso"]
            mk = d_obj["calibrators"]["M_kuppers"]
            m6 = d_obj["calibrators"]["M6"]
            t.append(
                f"{_tex_escape(DETECTOR_LABELS[det])} & {_tex_escape(DOMAIN_LABELS[dom])} & {d_obj['mAP50']:.4f} & "
                f"{m0['d_ece']:.4f}/{m0['scale_2d_ece']:.4f}/{m0['failure_auroc']:.4f} & "
                f"{m1['d_ece']:.4f}/{m1['scale_2d_ece']:.4f}/{m1['failure_auroc']:.4f} & "
                f"{mi['d_ece']:.4f}/{mi['scale_2d_ece']:.4f}/{mi['nll']:.4f} & "
                f"{mk['d_ece']:.4f}/{mk['scale_2d_ece']:.4f}/{mk['nll']:.4f}/{mk['failure_auroc']:.4f} & "
                f"{m6['d_ece']:.4f}/{m6['scale_2d_ece']:.4f}/{m6['nll']:.4f}/{m6['failure_auroc']:.4f} \\\\"
            )
        if d_idx < len(DETECTORS) - 1:
            t.append("\\midrule")
    t.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    t.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Calibration ablation ladder (M0--M6 + M\\_iso + M\\_kuppers, equal {ece_bins}-bin ECE) on ID clear daytime and mean across four shifted domains. M\\_kuppers implements the independent logistic calibration of K\\\"uppers et al. (CVPRW 2020, Eq. 5 of [3]) on $[\\mathrm{{logit}}(s), c_x, c_y, w, h]$.}}",
        "\\label{tab:ablation}",
        "\\begin{tabular}{llccccccccc}",
        "\\toprule",
        "Detector & Cal & ID D-ECE & ID 2D-ECE & ID NLL & ID AUROC & Shift D-ECE & Shift 2D-ECE & Shift NLL & Shift AUROC & ID S/M/L ECE \\\\",
        "\\midrule",
    ])
    for d_idx, det in enumerate(DETECTORS):
        s = all_data[det]
        for cal in CALIBRATOR_ORDER:
            id_c = s["calibration"]["test_id_clear_day"]["calibrators"][cal]
            bs = id_c["by_scale"]
            t.append(
                f"{_tex_escape(DETECTOR_LABELS[det])} & {_tex_escape(cal)} & "
                f"{id_c['d_ece']:.4f} & {id_c['scale_2d_ece']:.4f} & {id_c['nll']:.4f} & {id_c['failure_auroc']:.4f} & "
                f"{_mean_metric(s, SHIFT_DOMAINS, cal, 'd_ece'):.4f} & "
                f"{_mean_metric(s, SHIFT_DOMAINS, cal, 'scale_2d_ece'):.4f} & "
                f"{_mean_metric(s, SHIFT_DOMAINS, cal, 'nll'):.4f} & "
                f"{_mean_metric(s, SHIFT_DOMAINS, cal, 'failure_auroc'):.4f} & "
                f"{bs['small']['ece']:.4f}/{bs['medium']['ece']:.4f}/{bs['large']['ece']:.4f} \\\\"
            )
        if d_idx < len(DETECTORS) - 1:
            t.append("\\midrule")
    t.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    t.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Post-proposal conditional Conformal Risk Control ($\\alpha={alpha:.2f}$, matched GT only) across domains. C0 runs on M6 scores; C3 is transductive. $*$ marks a degenerate near-zero operating point ($\\tau < 5\\times 10^{{-4}}$, displayed as 0.000; on Grounding DINO-T, C0 uses $\\tau=0.00017$ near the 300-box cap).}}",
        "\\label{tab:conformal}",
        "\\begin{tabular}{lllccccc}",
        "\\toprule",
        "Detector & Domain & Controller & $\\tau$ & FNR [95\\% CI] & Box FDR & FPPI & Coverage \\\\",
        "\\midrule",
    ])
    ctrl_specs = [
        ("C0_", "C0 Fixed-90\\% (M6)"),
        ("C1_", "C1 Split-CRC (Raw)"),
        ("C2_", "C2 Split-CRC (M6)"),
        ("C3_", "C3 QW-CRC (M6, trans.)"),
        ("C4_", "C4 Mondrian-CRC (M6)"),
    ]
    for d_idx, det in enumerate(DETECTORS):
        s = all_data[det]
        for dom in DOMAINS:
            cdict = s["conformal"][dom]
            for prefix, label in ctrl_specs:
                ck = _find_ctrl_key(cdict, prefix)
                cv = cdict[ck]
                flag = "$*$" if float(cv["threshold"]) < 5e-4 else ""
                t.append(
                    f"{_tex_escape(DETECTOR_LABELS[det])} & {_tex_escape(DOMAIN_LABELS[dom])} & {label} & "
                    f"{cv['threshold']:.3f} & {cv['fnr']:.4f}{flag} [{cv['fnr_ci_low']:.4f}, {cv['fnr_ci_high']:.4f}] & "
                    f"{cv['fdr']:.4f} & {cv['fppi']:.2f} & {cv['coverage']:.3f} \\\\"
                )
        if d_idx < len(DETECTORS) - 1:
            t.append("\\midrule")
    t.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    t.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Unconditional zero-retrain recall ceiling and total missed-object rate (unconditional FNR; image-averaged, box-unweighted) for C0--C4 across all four detectors.}",
        "\\label{tab:uncond_fnr}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Detector & Domain & Images & Recall Ceiling ($\\tau\\to 0$) & Uncond. $\\mathrm{FNR}_{\\min}$ & Uncond. FNR (C0/C1/C2/C3/C4) \\\\",
        "\\midrule",
    ])
    for d_idx, det in enumerate(DETECTORS):
        s = all_data[det]
        for dom in DOMAINS:
            d_obj = s["calibration"][dom]
            cdict = s["conformal"][dom]
            uf = [
                float(cdict[_find_ctrl_key(cdict, p)].get("unconditional_fnr", float("nan")))
                for p in ("C0_", "C1_", "C2_", "C3_", "C4_")
            ]
            t.append(
                f"{_tex_escape(DETECTOR_LABELS[det])} & {_tex_escape(DOMAIN_LABELS[dom])} & {d_obj.get('num_images', 0)} & "
                f"{d_obj.get('unconditional_recall_ceiling', float('nan')):.4f} & "
                f"{d_obj.get('unconditional_fnr_min', float('nan')):.4f} & "
                f"{uf[0]:.4f}/{uf[1]:.4f}/{uf[2]:.4f}/{uf[3]:.4f}/{uf[4]:.4f} \\\\"
            )
        if d_idx < len(DETECTORS) - 1:
            t.append("\\midrule")
    t.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    t.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Safety-critical subset: BDD Mean-Shift averages Night/Rain/Fog-Snow (all 4 classes); DAWN contains pedestrian only. $*$ denotes degenerate keep-all ($\\tau=0$, coverage$=1$).}}",
        "\\label{tab:safety_critical}",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Detector & Split & M0 (2D/AUROC) & M1 (2D/AUROC) & M6 (2D/AUROC) & C1 (FNR/FDR/FPPI) & C2 (FNR/FDR/FPPI) & C3 (FNR/FDR/FPPI) \\\\",
        "\\midrule",
    ])
    for d_idx, det in enumerate(DETECTORS):
        sd = safety_data[det]
        for split_label, dom_list in [
            ("ID Clear", ["test_id_clear_day"]),
            ("Night", ["test_shift_night"]),
            ("BDD Mean-Shift", BDD_SHIFT_DOMAINS),
            ("DAWN (ped. only)", ["all_dawn"]),
        ]:
            c3_tau_zero = any(
                float(sd["conformal"][d][_find_ctrl_key(sd["conformal"][d], "C3_")]["threshold"]) <= 1e-6
                for d in dom_list
            )
            c3_flag = "$*$" if c3_tau_zero else ""
            t.append(
                f"{_tex_escape(DETECTOR_LABELS[det])} & {split_label} & "
                f"{_mean_metric(sd, dom_list, 'M0', 'scale_2d_ece'):.4f}/{_mean_metric(sd, dom_list, 'M0', 'failure_auroc'):.4f} & "
                f"{_mean_metric(sd, dom_list, 'M1', 'scale_2d_ece'):.4f}/{_mean_metric(sd, dom_list, 'M1', 'failure_auroc'):.4f} & "
                f"{_mean_metric(sd, dom_list, 'M6', 'scale_2d_ece'):.4f}/{_mean_metric(sd, dom_list, 'M6', 'failure_auroc'):.4f} & "
                f"{_mean_conformal(sd, dom_list, 'C1_', 'fnr'):.4f}/{_mean_conformal(sd, dom_list, 'C1_', 'fdr'):.4f}/{_mean_conformal(sd, dom_list, 'C1_', 'fppi'):.2f} & "
                f"{_mean_conformal(sd, dom_list, 'C2_', 'fnr'):.4f}/{_mean_conformal(sd, dom_list, 'C2_', 'fdr'):.4f}/{_mean_conformal(sd, dom_list, 'C2_', 'fppi'):.2f} & "
                f"{_mean_conformal(sd, dom_list, 'C3_', 'fnr'):.4f}{c3_flag}/{_mean_conformal(sd, dom_list, 'C3_', 'fdr'):.4f}/{_mean_conformal(sd, dom_list, 'C3_', 'fppi'):.2f} \\\\"
            )
        if d_idx < len(DETECTORS) - 1:
            t.append("\\midrule")
    t.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    if ms_data is not None:
        t.append(_build_multiseed_latex(ms_data))

    return "\n".join(t)


def _plot_fig1_scale_miscalibration(all_data: dict[str, dict], out_path: Path) -> None:
    models = ["M0", "M1", "M_iso", "M_kuppers", "M3", "M6"]
    model_labels = ["M0", "M1", "M_iso", "M_kuppers", "M3", "M6"]
    scales = ["small", "medium", "large"]
    scale_colors = ["#d1495b", "#4a6fa5", "#2a9d8f"]
    x = np.arange(len(models))
    width = 0.25

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8), sharey=False)
    for ax, det in zip(axes.flat, DETECTORS):
        id_cals = all_data[det]["calibration"]["test_id_clear_day"]["calibrators"]
        for s_idx, sc_name in enumerate(scales):
            vals = [id_cals[m]["by_scale"][sc_name]["ece"] for m in models]
            ax.bar(
                x + (s_idx - 1) * width,
                vals,
                width=width,
                label=sc_name.capitalize(),
                color=scale_colors[s_idx],
            )
        ax.set_title(DETECTOR_LABELS[det], fontweight="bold")
        ax.set_xticks(x, model_labels)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.set_ylabel("10-bin D-ECE (lower is better)")
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Scale-Stratified Miscalibration (ID Clear Daytime, 10-bin ECE)", y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_crc_shift_control(all_data: dict[str, dict], out_path: Path) -> None:
    alpha = float(next(iter(all_data.values()))["alpha"])
    ctrl_specs = [
        ("C1_", "C1 Split-CRC (Raw)", "#e76f51"),
        ("C2_", "C2 Split-CRC (M6)", "#4a6fa5"),
        ("C3_", "C3 QW-CRC (M6, trans.)", "#2a9d8f"),
        ("C4_", "C4 Mondrian-CRC (M6)", "#6d597a"),
    ]
    x = np.arange(len(DOMAINS))
    width = 0.20
    dom_labels = [DOMAIN_LABELS[d] for d in DOMAINS]

    global_hi = alpha
    for det in DETECTORS:
        for dom in DOMAINS:
            cdict = all_data[det]["conformal"][dom]
            for prefix, _, _ in ctrl_specs:
                cv = cdict[_find_ctrl_key(cdict, prefix)]
                global_hi = max(global_hi, float(cv["fnr_ci_high"]))

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0), sharey=True)
    for ax, det in zip(axes.flat, DETECTORS):
        for c_idx, (prefix, label, color) in enumerate(ctrl_specs):
            means, err_lo, err_hi = [], [], []
            for dom in DOMAINS:
                cdict = all_data[det]["conformal"][dom]
                cv = cdict[_find_ctrl_key(cdict, prefix)]
                m = float(cv["fnr"])
                means.append(m)
                err_lo.append(max(0.0, m - float(cv["fnr_ci_low"])))
                err_hi.append(max(0.0, float(cv["fnr_ci_high"]) - m))
            offset = (c_idx - (len(ctrl_specs) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                means,
                width=width,
                yerr=[err_lo, err_hi],
                capsize=2.0,
                label=label,
                color=color,
                error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
            )
        ax.axhline(alpha, color="#d1495b", linestyle="--", linewidth=1.4, label=f"Target α={alpha:.2f}")
        ax.set_title(DETECTOR_LABELS[det], fontweight="bold")
        ax.set_xticks(x, dom_labels, rotation=15, ha="right")
        ax.set_ylabel("Post-proposal FNR")
        ax.set_ylim(0.0, global_hi * 1.18)
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=9)
    fig.suptitle(f"Post-Proposal Conditional FNR Under Shift (Disjoint Split, Target α = {alpha:.2f})", y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_fdr_fppi_tradeoff(all_data: dict[str, dict], out_path: Path) -> None:
    ctrl_specs = [
        ("C1_", "C1 Split-CRC (Raw)", "#e76f51"),
        ("C2_", "C2 Split-CRC (M6)", "#4a6fa5"),
        ("C3_", "C3 QW-CRC (M6, trans.)", "#2a9d8f"),
    ]
    x = np.arange(len(DOMAINS))
    width = 0.25
    dom_labels = [DOMAIN_LABELS[d] for d in DOMAINS]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0))
    for ax, det in zip(axes.flat, DETECTORS):
        ax_fppi = ax.twinx()
        for c_idx, (prefix, label, color) in enumerate(ctrl_specs):
            fdrs, fppis = [], []
            for dom in DOMAINS:
                cdict = all_data[det]["conformal"][dom]
                cv = cdict[_find_ctrl_key(cdict, prefix)]
                fdrs.append(float(cv["fdr"]))
                fppis.append(float(cv["fppi"]))
            offset = (c_idx - 1) * width
            ax.bar(x + offset, fdrs, width=width, label=f"{label} (FDR)", color=color, alpha=0.85)
            ax_fppi.plot(
                x + offset,
                fppis,
                marker="o",
                markersize=4.5,
                linestyle="--",
                linewidth=1.3,
                color=color,
                markeredgecolor="#111111",
                markeredgewidth=0.6,
            )
        ax.set_title(DETECTOR_LABELS[det], fontweight="bold")
        ax.set_xticks(x, dom_labels, rotation=15, ha="right")
        ax.set_ylabel("Box FDR (bars)")
        ax.set_ylim(0.0, 1.0)
        ax.grid(axis="y", alpha=0.25)
        ax_fppi.set_ylabel("FPPI (dashed; within-detector)")

    h1, l1 = axes[0, 0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Box FDR (Bars) and FPPI (Lines) Across Domains", y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_fig4_fnr_fppi_curve(all_data: dict[str, dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0))
    for ax, det in zip(axes.flat, DETECTORS):
        for dom, ls, dom_tag in [("test_id_clear_day", "-", "ID"), ("test_shift_night", "--", "Night")]:
            cdict = all_data[det]["conformal"][dom]
            rc = cdict.get("_risk_curve")
            if not rc:
                continue
            ax.plot(rc["raw"]["fnr"], rc["raw"]["fppi"], linestyle=ls, color="#e76f51", linewidth=1.6, label=f"Raw ({dom_tag})")
            ax.plot(rc["cal"]["fnr"], rc["cal"]["fppi"], linestyle=ls, color="#4a6fa5", linewidth=1.6, label=f"M6 ({dom_tag})")

            if dom == "test_id_clear_day":
                for prefix, marker, color, mlabel in [
                    ("C0_", "s", "#6c757d", "C0"),
                    ("C1_", "o", "#e76f51", "C1"),
                    ("C2_", "^", "#4a6fa5", "C2"),
                ]:
                    cv = cdict[_find_ctrl_key(cdict, prefix)]
                    ax.scatter([cv["fnr"]], [cv["fppi"]], marker=marker, s=55, color=color, edgecolor="#111111", zorder=5, label=f"{mlabel} (ID)")
            else:
                cv3 = cdict[_find_ctrl_key(cdict, "C3_")]
                ax.scatter([cv3["fnr"]], [cv3["fppi"]], marker="*", s=110, color="#2a9d8f", edgecolor="#111111", zorder=6, label="C3 (Night)")

        ax.axvline(float(all_data[det]["alpha"]), color="#d1495b", linestyle=":", linewidth=1.2)
        ax.set_title(DETECTOR_LABELS[det], fontweight="bold")
        ax.set_xlabel("Post-proposal FNR (lower is better)")
        ax.set_ylabel("FPPI (lower is better)")
        ax.grid(alpha=0.25)
        ax.set_xlim(0.0, 0.55)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.005), fontsize=8.5)
    fig.suptitle("FNR–FPPI Risk Trade-off Curves (Raw vs. M6; Operating Points C0–C3)", y=1.05, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_data = _load_summaries(Path(args.outputs_dir))
    safety_data = _load_summaries(Path(args.safety_dir))

    ms_path = Path(args.multiseed_json) if args.multiseed_json else (out_dir / "multiseed_stability.json")
    ms_data = json.loads(ms_path.read_text(encoding="utf-8")) if ms_path.exists() else None

    (out_dir / "paper_tables.md").write_text(
        _build_markdown(all_data, safety_data, ms_data=ms_data), encoding="utf-8"
    )
    (out_dir / "paper_tables.tex").write_text(
        _build_latex(all_data, safety_data, ms_data=ms_data), encoding="utf-8"
    )

    _plot_fig1_scale_miscalibration(all_data, out_dir / "fig1_scale_miscalibration.png")
    _plot_fig2_crc_shift_control(all_data, out_dir / "fig2_crc_shift_control.png")
    _plot_fig3_fdr_fppi_tradeoff(all_data, out_dir / "fig3_fdr_fppi_tradeoff.png")
    _plot_fig4_fnr_fppi_curve(all_data, out_dir / "fig4_fnr_fppi_curve.png")
    print(f"Aggregated 4-detector tables and 4 figures written to {out_dir}")


if __name__ == "__main__":
    main()
