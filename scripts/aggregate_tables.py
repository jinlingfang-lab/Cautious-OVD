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
DOMAIN_LABELS = {
    "test_id_clear_day": "ID Clear",
    "test_shift_night": "Night",
    "test_shift_rain": "Rain",
    "test_shift_fog_snow": "Fog/Snow",
    "all_dawn": "DAWN",
}
CALIBRATOR_ORDER = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate 4-detector benchmark results for paper.")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--safety-dir", type=str, default="outputs_safety")
    parser.add_argument("--out-dir", type=str, default="outputs/paper")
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


def _mean_metric(summary: dict, domains: list[str], section: str, model_key: str, metric: str) -> float:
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


def _build_markdown(all_data: dict[str, dict], safety_data: dict[str, dict]) -> str:
    alpha = float(next(iter(all_data.values()))["alpha"])
    lines: list[str] = [
        "# Cautious-OVD: 4-Detector Paper Tables",
        "",
        f"Target conditional FNR budget: `alpha = {alpha:.2f}`. "
        "Calibrators `M0` (Raw), `M1` (Global Platt), `M2` (Class Platt), `M3` (Scale), "
        "`M4` (Scale + z-clipped Quality), `M5` (M4 + Prompt Consistency), "
        "`M6` (Class + Scale + z-clipped Quality + Prompt Consistency). "
        "Mean-Shift averages `test_shift_night`, `test_shift_rain`, `test_shift_fog_snow`, and `all_dawn`.",
        "",
        "## Table 1: Cross-Detector Detection & Calibration Shift Summary",
        "| Detector | Domain | mAP@50 | M0 (D-ECE / 2D-ECE / AUROC) | M1 (D-ECE / 2D-ECE / AUROC) | M6 (D-ECE / 2D-ECE / NLL / AUROC) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for det in DETECTORS:
        s = all_data[det]
        for dom in DOMAINS:
            d_obj = s["calibration"][dom]
            m0 = d_obj["calibrators"]["M0"]
            m1 = d_obj["calibrators"]["M1"]
            m6 = d_obj["calibrators"]["M6"]
            lines.append(
                f"| {DETECTOR_LABELS[det]} | {DOMAIN_LABELS[dom]} | {d_obj['mAP50']:.4f} | "
                f"{m0['d_ece']:.4f} / {m0['scale_2d_ece']:.4f} / {m0['failure_auroc']:.4f} | "
                f"{m1['d_ece']:.4f} / {m1['scale_2d_ece']:.4f} / {m1['failure_auroc']:.4f} | "
                f"{m6['d_ece']:.4f} / {m6['scale_2d_ece']:.4f} / {m6['nll']:.4f} / {m6['failure_auroc']:.4f} |"
            )

    lines.extend([
        "",
        "## Table 2: Calibration Ablation Ladder (M0–M6)",
        "| Detector | Cal | ID D-ECE | ID 2D-ECE | ID NLL | ID AUROC | Shift D-ECE | Shift 2D-ECE | Shift NLL | Shift AUROC | ID S / M / L ECE |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for det in DETECTORS:
        s = all_data[det]
        for cal in CALIBRATOR_ORDER:
            id_c = s["calibration"]["test_id_clear_day"]["calibrators"][cal]
            bs = id_c["by_scale"]
            lines.append(
                f"| {DETECTOR_LABELS[det]} | {cal} | "
                f"{id_c['d_ece']:.4f} | {id_c['scale_2d_ece']:.4f} | {id_c['nll']:.4f} | {id_c['failure_auroc']:.4f} | "
                f"{_mean_metric(s, SHIFT_DOMAINS, 'calibration', cal, 'd_ece'):.4f} | "
                f"{_mean_metric(s, SHIFT_DOMAINS, 'calibration', cal, 'scale_2d_ece'):.4f} | "
                f"{_mean_metric(s, SHIFT_DOMAINS, 'calibration', cal, 'nll'):.4f} | "
                f"{_mean_metric(s, SHIFT_DOMAINS, 'calibration', cal, 'failure_auroc'):.4f} | "
                f"{bs['small']['ece']:.4f} / {bs['medium']['ece']:.4f} / {bs['large']['ece']:.4f} |"
            )

    lines.extend([
        "",
        f"## Table 3: Conditional Conformal Risk Control (alpha = {alpha:.2f})",
        "| Detector | Domain | Controller | Tau | FNR [95% CI] | Box FDR | FPPI | Coverage |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    ctrl_specs = [
        ("C0_", "C0 Fixed-90%"),
        ("C1_", "C1 Split-CRC (Raw)"),
        ("C2_", "C2 Split-CRC (M6)"),
        ("C3_", "C3 QW-CRC (M6)"),
    ]
    for det in DETECTORS:
        s = all_data[det]
        for dom in DOMAINS:
            cdict = s["conformal"][dom]
            for prefix, label in ctrl_specs:
                ck = _find_ctrl_key(cdict, prefix)
                cv = cdict[ck]
                lines.append(
                    f"| {DETECTOR_LABELS[det]} | {DOMAIN_LABELS[dom]} | {label} | {cv['threshold']:.3f} | "
                    f"{cv['fnr']:.4f} [{cv['fnr_ci_low']:.4f}, {cv['fnr_ci_high']:.4f}] | "
                    f"{cv['fdr']:.4f} | {cv['fppi']:.2f} | {cv['coverage']:.3f} |"
                )

    lines.extend([
        "",
        "## Table 4: Safety-Critical Classes (pedestrian, rider, traffic light, traffic sign)",
        "| Detector | Split | M0 (2D-ECE / AUROC) | M1 (2D-ECE / AUROC) | M6 (2D-ECE / AUROC) | C1 (FNR / FDR / FPPI) | C2 (FNR / FDR / FPPI) | C3 (FNR / FDR / FPPI) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for det in DETECTORS:
        sd = safety_data[det]
        for split_label, dom_list in [
            ("ID Clear", ["test_id_clear_day"]),
            ("Night", ["test_shift_night"]),
            ("Mean-Shift", SHIFT_DOMAINS),
        ]:
            m0_2d = _mean_metric(sd, dom_list, "calibration", "M0", "scale_2d_ece")
            m0_au = _mean_metric(sd, dom_list, "calibration", "M0", "failure_auroc")
            m1_2d = _mean_metric(sd, dom_list, "calibration", "M1", "scale_2d_ece")
            m1_au = _mean_metric(sd, dom_list, "calibration", "M1", "failure_auroc")
            m6_2d = _mean_metric(sd, dom_list, "calibration", "M6", "scale_2d_ece")
            m6_au = _mean_metric(sd, dom_list, "calibration", "M6", "failure_auroc")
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
            c3_str = (
                f"{_mean_conformal(sd, dom_list, 'C3_', 'fnr'):.4f} / "
                f"{_mean_conformal(sd, dom_list, 'C3_', 'fdr'):.4f} / "
                f"{_mean_conformal(sd, dom_list, 'C3_', 'fppi'):.2f}"
            )
            lines.append(
                f"| {DETECTOR_LABELS[det]} | {split_label} | "
                f"{m0_2d:.4f} / {m0_au:.4f} | {m1_2d:.4f} / {m1_au:.4f} | {m6_2d:.4f} / {m6_au:.4f} | "
                f"{c1_str} | {c2_str} | {c3_str} |"
            )

    return "\n".join(lines) + "\n"


def _build_latex(all_data: dict[str, dict], safety_data: dict[str, dict]) -> str:
    alpha = float(next(iter(all_data.values()))["alpha"])
    t: list[str] = [
        "% Auto-generated by scripts/aggregate_tables.py — requires \\usepackage{booktabs}",
        "",
        "% Table 1: Cross-Detector Detection & Calibration Shift Summary",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Cross-detector detection performance ($\\mathrm{mAP}_{50}$) and calibration under in-distribution and adverse-weather shift.}",
        "\\label{tab:main_shift}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Detector & Domain & mAP@50 & M0 (D-ECE / 2D-ECE / AUROC) & M1 (D-ECE / 2D-ECE / AUROC) & M6 (D-ECE / 2D-ECE / NLL / AUROC) \\\\",
        "\\midrule",
    ]
    for d_idx, det in enumerate(DETECTORS):
        s = all_data[det]
        for dom in DOMAINS:
            d_obj = s["calibration"][dom]
            m0 = d_obj["calibrators"]["M0"]
            m1 = d_obj["calibrators"]["M1"]
            m6 = d_obj["calibrators"]["M6"]
            t.append(
                f"{_tex_escape(DETECTOR_LABELS[det])} & {_tex_escape(DOMAIN_LABELS[dom])} & {d_obj['mAP50']:.4f} & "
                f"{m0['d_ece']:.4f} / {m0['scale_2d_ece']:.4f} / {m0['failure_auroc']:.4f} & "
                f"{m1['d_ece']:.4f} / {m1['scale_2d_ece']:.4f} / {m1['failure_auroc']:.4f} & "
                f"{m6['d_ece']:.4f} / {m6['scale_2d_ece']:.4f} / {m6['nll']:.4f} / {m6['failure_auroc']:.4f} \\\\"
            )
        if d_idx < len(DETECTORS) - 1:
            t.append("\\midrule")
    t.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    t.extend([
        "% Table 2: Calibration Ablation Ladder M0-M6",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Calibration ablation ladder (M0--M6) on ID clear daytime and mean across the four shifted domains (Night, Rain, Fog/Snow, DAWN).}",
        "\\label{tab:ablation}",
        "\\begin{tabular}{llccccccccc}",
        "\\toprule",
        "Detector & Cal & ID D-ECE & ID 2D-ECE & ID NLL & ID AUROC & Shift D-ECE & Shift 2D-ECE & Shift NLL & Shift AUROC & ID S / M / L ECE \\\\",
        "\\midrule",
    ])
    for d_idx, det in enumerate(DETECTORS):
        s = all_data[det]
        for cal in CALIBRATOR_ORDER:
            id_c = s["calibration"]["test_id_clear_day"]["calibrators"][cal]
            bs = id_c["by_scale"]
            t.append(
                f"{_tex_escape(DETECTOR_LABELS[det])} & {cal} & "
                f"{id_c['d_ece']:.4f} & {id_c['scale_2d_ece']:.4f} & {id_c['nll']:.4f} & {id_c['failure_auroc']:.4f} & "
                f"{_mean_metric(s, SHIFT_DOMAINS, 'calibration', cal, 'd_ece'):.4f} & "
                f"{_mean_metric(s, SHIFT_DOMAINS, 'calibration', cal, 'scale_2d_ece'):.4f} & "
                f"{_mean_metric(s, SHIFT_DOMAINS, 'calibration', cal, 'nll'):.4f} & "
                f"{_mean_metric(s, SHIFT_DOMAINS, 'calibration', cal, 'failure_auroc'):.4f} & "
                f"{bs['small']['ece']:.4f} / {bs['medium']['ece']:.4f} / {bs['large']['ece']:.4f} \\\\"
            )
        if d_idx < len(DETECTORS) - 1:
            t.append("\\midrule")
    t.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    t.extend([
        "% Table 3: Conditional Conformal Risk Control",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Conditional Conformal Risk Control ($\\alpha={alpha:.2f}$) across domains for all four detectors.}}",
        "\\label{tab:conformal}",
        "\\begin{tabular}{lllccccc}",
        "\\toprule",
        "Detector & Domain & Controller & $\\tau$ & FNR [95\\% CI] & Box FDR & FPPI & Coverage \\\\",
        "\\midrule",
    ])
    ctrl_specs = [
        ("C0_", "C0 Fixed-90\\%"),
        ("C1_", "C1 Split-CRC (Raw)"),
        ("C2_", "C2 Split-CRC (M6)"),
        ("C3_", "C3 QW-CRC (M6)"),
    ]
    for d_idx, det in enumerate(DETECTORS):
        s = all_data[det]
        for dom in DOMAINS:
            cdict = s["conformal"][dom]
            for prefix, label in ctrl_specs:
                ck = _find_ctrl_key(cdict, prefix)
                cv = cdict[ck]
                t.append(
                    f"{_tex_escape(DETECTOR_LABELS[det])} & {_tex_escape(DOMAIN_LABELS[dom])} & {label} & "
                    f"{cv['threshold']:.3f} & {cv['fnr']:.4f} [{cv['fnr_ci_low']:.4f}, {cv['fnr_ci_high']:.4f}] & "
                    f"{cv['fdr']:.4f} & {cv['fppi']:.2f} & {cv['coverage']:.3f} \\\\"
                )
        if d_idx < len(DETECTORS) - 1:
            t.append("\\midrule")
    t.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    t.extend([
        "% Table 4: Safety-Critical Classes",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Safety-critical subset (pedestrian, rider, traffic light, traffic sign): calibration and conditional CRC ($\\alpha={alpha:.2f}$).}}",
        "\\label{tab:safety_critical}",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Detector & Split & M0 (2D-ECE/AUROC) & M1 (2D-ECE/AUROC) & M6 (2D-ECE/AUROC) & C1 (FNR/FDR/FPPI) & C2 (FNR/FDR/FPPI) & C3 (FNR/FDR/FPPI) \\\\",
        "\\midrule",
    ])
    for d_idx, det in enumerate(DETECTORS):
        sd = safety_data[det]
        for split_label, dom_list in [
            ("ID Clear", ["test_id_clear_day"]),
            ("Night", ["test_shift_night"]),
            ("Mean-Shift", SHIFT_DOMAINS),
        ]:
            t.append(
                f"{_tex_escape(DETECTOR_LABELS[det])} & {split_label} & "
                f"{_mean_metric(sd, dom_list, 'calibration', 'M0', 'scale_2d_ece'):.4f}/{_mean_metric(sd, dom_list, 'calibration', 'M0', 'failure_auroc'):.4f} & "
                f"{_mean_metric(sd, dom_list, 'calibration', 'M1', 'scale_2d_ece'):.4f}/{_mean_metric(sd, dom_list, 'calibration', 'M1', 'failure_auroc'):.4f} & "
                f"{_mean_metric(sd, dom_list, 'calibration', 'M6', 'scale_2d_ece'):.4f}/{_mean_metric(sd, dom_list, 'calibration', 'M6', 'failure_auroc'):.4f} & "
                f"{_mean_conformal(sd, dom_list, 'C1_', 'fnr'):.4f}/{_mean_conformal(sd, dom_list, 'C1_', 'fdr'):.4f}/{_mean_conformal(sd, dom_list, 'C1_', 'fppi'):.2f} & "
                f"{_mean_conformal(sd, dom_list, 'C2_', 'fnr'):.4f}/{_mean_conformal(sd, dom_list, 'C2_', 'fdr'):.4f}/{_mean_conformal(sd, dom_list, 'C2_', 'fppi'):.2f} & "
                f"{_mean_conformal(sd, dom_list, 'C3_', 'fnr'):.4f}/{_mean_conformal(sd, dom_list, 'C3_', 'fdr'):.4f}/{_mean_conformal(sd, dom_list, 'C3_', 'fppi'):.2f} \\\\"
            )
        if d_idx < len(DETECTORS) - 1:
            t.append("\\midrule")
    t.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    return "\n".join(t)


def _plot_fig1_scale_miscalibration(all_data: dict[str, dict], out_path: Path) -> None:
    models = ["M0", "M1", "M3", "M6"]
    model_labels = ["M0 Raw", "M1 Platt", "M3 Scale", "M6 Full"]
    scales = ["small", "medium", "large"]
    scale_colors = ["#d1495b", "#4a6fa5", "#2a9d8f"]
    x = np.arange(len(models))
    width = 0.25

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), sharey=False)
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
        ax.set_ylabel("D-ECE (lower is better)")
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Scale-Stratified Miscalibration (ID Clear Daytime)", y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_crc_shift_control(all_data: dict[str, dict], out_path: Path) -> None:
    alpha = float(next(iter(all_data.values()))["alpha"])
    ctrl_specs = [
        ("C1_", "C1 Split-CRC (Raw)", "#e76f51"),
        ("C2_", "C2 Split-CRC (M6)", "#4a6fa5"),
        ("C3_", "C3 QW-CRC (M6)", "#2a9d8f"),
    ]
    x = np.arange(len(DOMAINS))
    width = 0.25
    dom_labels = [DOMAIN_LABELS[d] for d in DOMAINS]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), sharey=True)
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
            ax.bar(
                x + (c_idx - 1) * width,
                means,
                width=width,
                yerr=[err_lo, err_hi],
                capsize=2.5,
                label=label,
                color=color,
                error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            )
        ax.axhline(alpha, color="#d1495b", linestyle="--", linewidth=1.4, label=f"Target α={alpha:.2f}")
        ax.set_title(DETECTOR_LABELS[det], fontweight="bold")
        ax.set_xticks(x, dom_labels, rotation=15, ha="right")
        ax.set_ylabel("Realized Conditional FNR")
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Conditional Conformal Risk Control Under Shift (Target α = {alpha:.2f})", y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_fdr_fppi_tradeoff(all_data: dict[str, dict], out_path: Path) -> None:
    ctrl_specs = [
        ("C1_", "C1 Split-CRC (Raw)", "#e76f51"),
        ("C2_", "C2 Split-CRC (M6)", "#4a6fa5"),
        ("C3_", "C3 QW-CRC (M6)", "#2a9d8f"),
    ]
    x = np.arange(len(DOMAINS))
    width = 0.25
    dom_labels = [DOMAIN_LABELS[d] for d in DOMAINS]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0))
    for ax, det in zip(axes.flat, DETECTORS):
        ax_fppi = ax.twinx()
        for c_idx, (prefix, label, color) in enumerate(ctrl_specs):
            fdrs = []
            fppis = []
            for dom in DOMAINS:
                cdict = all_data[det]["conformal"][dom]
                cv = cdict[_find_ctrl_key(cdict, prefix)]
                fdrs.append(float(cv["fdr"]))
                fppis.append(float(cv["fppi"]))
            offset = (c_idx - 1) * width
            ax.bar(
                x + offset,
                fdrs,
                width=width,
                label=f"{label} (FDR)",
                color=color,
                alpha=0.85,
            )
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
                label=f"{label} (FPPI)",
            )
        ax.set_title(DETECTOR_LABELS[det], fontweight="bold")
        ax.set_xticks(x, dom_labels, rotation=15, ha="right")
        ax.set_ylabel("Box FDR (bars)")
        ax.set_ylim(0.0, 1.0)
        ax.grid(axis="y", alpha=0.25)
        ax_fppi.set_ylabel("FPPI (dashed lines)")

    h1, l1 = axes[0, 0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("False Discovery Rate (Bars) and FPPI (Lines) Across Domains", y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_data = _load_summaries(Path(args.outputs_dir))
    safety_data = _load_summaries(Path(args.safety_dir))

    (out_dir / "paper_tables.md").write_text(_build_markdown(all_data, safety_data), encoding="utf-8")
    (out_dir / "paper_tables.tex").write_text(_build_latex(all_data, safety_data), encoding="utf-8")

    _plot_fig1_scale_miscalibration(all_data, out_dir / "fig1_scale_miscalibration.png")
    _plot_fig2_crc_shift_control(all_data, out_dir / "fig2_crc_shift_control.png")
    _plot_fig3_fdr_fppi_tradeoff(all_data, out_dir / "fig3_fdr_fppi_tradeoff.png")
    print(f"Aggregated 4-detector tables and figures written to {out_dir}")


if __name__ == "__main__":
    main()
