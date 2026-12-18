"""Publication-ready matplotlib visualizations for calibration and conformal risk."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot_reliability_diagram(
    conf_dict: dict[str, np.ndarray],
    is_tp: np.ndarray,
    title: str,
    save_path: str | Path,
    bins: int = 10,
) -> None:
    """Plot detection precision vs predicted confidence curves across calibrators."""
    y = np.asarray(is_tp, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6c757d", linewidth=1.2, label="perfect")

    palette = ["#d1495b", "#4a6fa5", "#2a9d8f", "#e9c46a", "#264653", "#8d99ae"]
    for idx, (label, conf) in enumerate(conf_dict.items()):
        c = np.asarray(conf, dtype=np.float64)
        xs, ys = [], []
        for i in range(bins):
            lo, hi = edges[i], edges[i + 1]
            mask = (c >= lo) & (c <= hi) if i == 0 else (c > lo) & (c <= hi)
            if mask.sum() >= 5:
                xs.append(float(c[mask].mean()))
                ys.append(float(y[mask].mean()))
        if xs:
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=1.8,
                color=palette[idx % len(palette)],
                label=label,
            )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Empirical TP rate (precision)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_scale_ece_bars(
    scale_results: dict[str, dict[str, dict[str, float]]],
    title: str,
    save_path: str | Path,
) -> None:
    """Grouped bar chart of D-ECE across Small / Medium / Large boxes per calibrator."""
    methods = list(scale_results.keys())
    scales = ["small", "medium", "large"]
    x = np.arange(len(methods))
    width = 0.25
    colors = ["#d1495b", "#4a6fa5", "#2a9d8f"]

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for s_idx, scale_name in enumerate(scales):
        vals = [scale_results[m][scale_name]["ece"] for m in methods]
        ax.bar(x + (s_idx - 1) * width, vals, width=width, label=scale_name, color=colors[s_idx])

    ax.set_xticks(x, methods, rotation=15, ha="right")
    ax.set_ylabel("D-ECE (lower is better)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_conformal_risk_summary(
    conformal_results: dict[str, dict[str, dict[str, float]]],
    alpha: float,
    save_path: str | Path,
) -> None:
    """Plot realized FNR vs target alpha and detection retention across domains."""
    domains = list(conformal_results.keys())
    controllers = list(next(iter(conformal_results.values())).keys())
    x = np.arange(len(domains))
    width = 0.8 / max(1, len(controllers))
    colors = ["#8d99ae", "#e76f51", "#4a6fa5", "#2a9d8f"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
    for idx, ctrl in enumerate(controllers):
        fnrs = [conformal_results[d][ctrl]["fnr"] for d in domains]
        covs = [conformal_results[d][ctrl]["coverage"] for d in domains]
        offset = (idx - (len(controllers) - 1) / 2.0) * width
        axes[0].bar(x + offset, fnrs, width=width, label=ctrl, color=colors[idx % len(colors)])
        axes[1].bar(x + offset, covs, width=width, label=ctrl, color=colors[idx % len(colors)])

    axes[0].axhline(alpha, color="#d1495b", linestyle="--", linewidth=1.4, label=f"target α={alpha:.2f}")
    axes[0].set_xticks(x, domains, rotation=15, ha="right")
    axes[0].set_ylabel("Realized image FNR")
    axes[0].set_title("Conformal FNR control across domain shifts")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_xticks(x, domains, rotation=15, ha="right")
    axes[1].set_ylabel("Retained box fraction")
    axes[1].set_title("Detection retention coverage")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
