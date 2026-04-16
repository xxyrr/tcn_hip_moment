"""
src/evaluation/visualization.py
Publication-quality figure generators for hip moment estimation evaluation.

Generates 7 figures:
  1. Predicted vs. Ground Truth Time Series
  2. Scatter Plot with Identity Line
  3. Bland-Altman Plot
  4. Error Distribution (Violin Plot)
  5. Gait-Cycle-Averaged Moment Curves
  6. Training Curves
  7. Cross-Subject Performance Summary (Box Plot)

All figures follow publication standards: 300 DPI, Arial font, colorblind-safe.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats as sp_stats

from .statistics import bland_altman

logger = logging.getLogger(__name__)

# ── Global Style ─────────────────────────────────────────────────────────────

# Colorblind-safe palette (Okabe-Ito)
COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
    "gray": "#999999",
    "light_blue": "#56B4E9",
}


def set_publication_style(font_family: str = "Arial") -> None:
    """Configure matplotlib for publication-quality output."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font_family, "DejaVu Sans", "Helvetica"],
        "font.size": 10,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
    })


def _save_figure(
    fig: plt.Figure,
    name: str,
    output_dir: str | Path,
    formats: list[str] = None,
    dpi: int = 300,
) -> None:
    """Save a figure in multiple formats."""
    if formats is None:
        formats = ["png", "svg", "pdf"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        path = output_dir / f"{name}.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"Saved figure: {name}")


# ── Figure 1: Predicted vs. Ground Truth Time Series ─────────────────────────

def plot_time_series(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fs: float = 200.0,
    n_cycles: int = 5,
    start_sample: int = 0,
    output_dir: str | Path = "./results/figures",
    subject_label: str = "",
    **kwargs,
) -> plt.Figure:
    """Plot predicted vs. ground truth moment time series.

    Parameters
    ----------
    y_true, y_pred : ndarray, shape (N,)
    fs : float
        Sampling rate for time axis.
    n_cycles : int
        Approximate number of gait cycles to show (~200 samples each).
    start_sample : int
        Starting index.
    """
    set_publication_style()

    n_show = min(n_cycles * 200, len(y_true) - start_sample)
    end = start_sample + n_show
    t = np.arange(start_sample, end) / fs

    y_t = y_true[start_sample:end]
    y_p = y_pred[start_sample:end]

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(t, y_t, color=COLORS["black"], linewidth=1.5, label="Ground Truth")
    ax.plot(t, y_p, color=COLORS["blue"], linewidth=1.2, label="Predicted", alpha=0.85)

    # Error shading
    ax.fill_between(
        t, y_t, y_p, alpha=0.15, color=COLORS["red"], label="Error"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Hip Moment (Nm/kg)")
    title = "Predicted vs. Ground Truth"
    if subject_label:
        title += f" — {subject_label}"
    ax.set_title(title)
    ax.legend(loc="upper right", framealpha=0.9)

    _save_figure(fig, f"fig1_time_series{'_' + subject_label if subject_label else ''}", output_dir, **kwargs)
    return fig


# ── Figure 2: Scatter Plot with Identity Line ────────────────────────────────

def plot_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject_ids: np.ndarray | None = None,
    output_dir: str | Path = "./results/figures",
    **kwargs,
) -> plt.Figure:
    """Scatter plot of predicted vs. ground truth with identity line.

    Parameters
    ----------
    y_true, y_pred : ndarray, shape (N,)
    subject_ids : ndarray of str, optional
        Subject label for each sample (for color-coding).
    """
    set_publication_style()

    fig, ax = plt.subplots(figsize=(5, 5))

    # Subsample for readability if too many points
    max_points = 50_000
    if len(y_true) > max_points:
        idx = np.random.choice(len(y_true), max_points, replace=False)
        y_t, y_p = y_true[idx], y_pred[idx]
        s_ids = subject_ids[idx] if subject_ids is not None else None
    else:
        y_t, y_p = y_true, y_pred
        s_ids = subject_ids

    if s_ids is not None:
        unique_subjects = sorted(set(s_ids))
        palette = sns.color_palette("colorblind", len(unique_subjects))
        for i, subj in enumerate(unique_subjects):
            mask = s_ids == subj
            ax.scatter(
                y_t[mask], y_p[mask], s=1, alpha=0.3,
                color=palette[i], label=subj, rasterized=True,
            )
    else:
        ax.scatter(y_t, y_p, s=1, alpha=0.2, color=COLORS["blue"], rasterized=True)

    # Identity line
    lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
    margin = (lims[1] - lims[0]) * 0.05
    lims = [lims[0] - margin, lims[1] + margin]
    ax.plot(lims, lims, "--", color=COLORS["gray"], linewidth=1, zorder=0)

    # Annotate R² and Pearson r
    r, _ = sp_stats.pearsonr(y_true, y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    ax.text(
        0.05, 0.92, f"R² = {r2:.3f}\nr = {r:.3f}",
        transform=ax.transAxes, fontsize=11, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )

    ax.set_xlabel("Ground Truth (Nm/kg)")
    ax.set_ylabel("Predicted (Nm/kg)")
    ax.set_title("Scatter: Predicted vs. Ground Truth")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")

    _save_figure(fig, "fig2_scatter", output_dir, **kwargs)
    return fig


# ── Figure 3: Bland-Altman Plot ──────────────────────────────────────────────

def plot_bland_altman(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: str | Path = "./results/figures",
    **kwargs,
) -> plt.Figure:
    """Bland-Altman plot with limits of agreement."""
    set_publication_style()

    ba = bland_altman(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 4))

    # Subsample for readability
    max_points = 50_000
    if len(ba.means) > max_points:
        idx = np.random.choice(len(ba.means), max_points, replace=False)
        means_plot = ba.means[idx]
        diffs_plot = ba.differences[idx]
    else:
        means_plot = ba.means
        diffs_plot = ba.differences

    ax.scatter(means_plot, diffs_plot, s=1, alpha=0.2, color=COLORS["blue"], rasterized=True)

    # Mean bias and limits of agreement
    ax.axhline(ba.mean_diff, color=COLORS["red"], linestyle="-", linewidth=1.2, label=f"Bias: {ba.mean_diff:.4f}")
    ax.axhline(ba.upper_loa, color=COLORS["gray"], linestyle="--", linewidth=1, label=f"+1.96 SD: {ba.upper_loa:.4f}")
    ax.axhline(ba.lower_loa, color=COLORS["gray"], linestyle="--", linewidth=1, label=f"−1.96 SD: {ba.lower_loa:.4f}")

    ax.set_xlabel("Mean of Predicted and Ground Truth (Nm/kg)")
    ax.set_ylabel("Difference: Predicted − Ground Truth (Nm/kg)")
    ax.set_title("Bland-Altman Plot")
    ax.legend(loc="upper right", fontsize=9)

    _save_figure(fig, "fig3_bland_altman", output_dir, **kwargs)
    return fig


# ── Figure 4: Error Distribution ─────────────────────────────────────────────

def plot_error_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: str | Path = "./results/figures",
    **kwargs,
) -> plt.Figure:
    """Histogram / violin of prediction errors."""
    set_publication_style()

    errors = y_pred - y_true

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Histogram
    ax1.hist(errors, bins=100, density=True, color=COLORS["blue"], alpha=0.7, edgecolor="white")
    ax1.axvline(0, color=COLORS["black"], linestyle="--", linewidth=1)
    ax1.set_xlabel("Prediction Error (Nm/kg)")
    ax1.set_ylabel("Density")
    ax1.set_title("Error Distribution")

    skew = float(sp_stats.skew(errors))
    kurt = float(sp_stats.kurtosis(errors))
    ax1.text(
        0.95, 0.92,
        f"Skew: {skew:.3f}\nKurt: {kurt:.3f}\nMean: {np.mean(errors):.4f}",
        transform=ax1.transAxes, fontsize=9, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )

    # Violin plot
    parts = ax2.violinplot(errors, showmeans=True, showmedians=True)
    for pc in parts["bodies"]:
        pc.set_facecolor(COLORS["blue"])
        pc.set_alpha(0.6)
    ax2.set_ylabel("Prediction Error (Nm/kg)")
    ax2.set_title("Error Violin")
    ax2.set_xticks([])

    fig.tight_layout()
    _save_figure(fig, "fig4_error_distribution", output_dir, **kwargs)
    return fig


# ── Figure 5: Gait-Cycle-Averaged Moment Curves ──────────────────────────────

def plot_gait_cycle_average(
    gc_results: dict,
    output_dir: str | Path = "./results/figures",
    **kwargs,
) -> plt.Figure:
    """Plot gait-cycle-averaged predicted vs. ground truth.

    Parameters
    ----------
    gc_results : dict
        Output from ``gait_cycle.compute_gait_cycle_averages()``.
    """
    set_publication_style()

    pct = gc_results["percent_gait_cycle"]
    fig, ax = plt.subplots(figsize=(7, 4))

    # Ground truth: mean ± SD
    ax.fill_between(
        pct,
        gc_results["true_mean"] - gc_results["true_std"],
        gc_results["true_mean"] + gc_results["true_std"],
        alpha=0.2, color=COLORS["gray"],
    )
    ax.plot(pct, gc_results["true_mean"], color=COLORS["black"], linewidth=1.5, label="Ground Truth")

    # Predicted: mean ± SD
    ax.fill_between(
        pct,
        gc_results["pred_mean"] - gc_results["pred_std"],
        gc_results["pred_mean"] + gc_results["pred_std"],
        alpha=0.2, color=COLORS["blue"],
    )
    ax.plot(pct, gc_results["pred_mean"], color=COLORS["blue"], linewidth=1.5, label="Predicted")

    ax.set_xlabel("% Gait Cycle")
    ax.set_ylabel("Hip Moment (Nm/kg)")
    ax.set_title(f"Gait-Cycle-Averaged Hip Moment (n={gc_results['n_cycles']} cycles)")
    ax.set_xlim(0, 100)
    ax.legend()

    _save_figure(fig, "fig5_gait_cycle_average", output_dir, **kwargs)
    return fig


# ── Figure 6: Training Curves ────────────────────────────────────────────────

def plot_training_curves(
    fold_histories: list[dict],
    output_dir: str | Path = "./results/figures",
    **kwargs,
) -> plt.Figure:
    """Plot training and validation loss across folds.

    Parameters
    ----------
    fold_histories : list of dict
        Each dict has "train_history" and "val_history" lists.
    """
    set_publication_style()

    fig, ax = plt.subplots(figsize=(7, 4))

    for i, hist in enumerate(fold_histories):
        epochs = np.arange(1, len(hist["train_history"]) + 1)
        alpha = 0.3 if len(fold_histories) > 5 else 0.6
        ax.plot(epochs, hist["train_history"], color=COLORS["blue"], alpha=alpha, linewidth=0.5)
        ax.plot(epochs, hist["val_history"], color=COLORS["orange"], alpha=alpha, linewidth=0.5)

    # Legend placeholders
    ax.plot([], [], color=COLORS["blue"], linewidth=1.5, label="Train Loss")
    ax.plot([], [], color=COLORS["orange"], linewidth=1.5, label="Val Loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title(f"Training Curves ({len(fold_histories)} LOSO Folds)")
    ax.legend()
    ax.set_yscale("log")

    _save_figure(fig, "fig6_training_curves", output_dir, **kwargs)
    return fig


# ── Figure 7: Cross-Subject Performance Summary ──────────────────────────────

def plot_subject_performance(
    per_fold_metrics: list[dict[str, float]],
    subjects: list[str],
    output_dir: str | Path = "./results/figures",
    **kwargs,
) -> plt.Figure:
    """Box plots of per-subject RMSE and R².

    Parameters
    ----------
    per_fold_metrics : list of dict
        One metric dict per fold/subject.
    subjects : list of str
        Subject labels.
    """
    set_publication_style()

    rmse_vals = [m["rmse"] for m in per_fold_metrics]
    r2_vals = [m["r_squared"] for m in per_fold_metrics]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # RMSE bar chart
    x = np.arange(len(subjects))
    ax1.bar(x, rmse_vals, color=COLORS["blue"], alpha=0.8, edgecolor="white")
    ax1.axhline(np.mean(rmse_vals), color=COLORS["red"], linestyle="--", linewidth=1,
                label=f"Mean: {np.mean(rmse_vals):.4f}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(subjects, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("RMSE (Nm/kg)")
    ax1.set_title("Per-Subject RMSE")
    ax1.legend()

    # R² bar chart
    ax2.bar(x, r2_vals, color=COLORS["green"], alpha=0.8, edgecolor="white")
    ax2.axhline(np.mean(r2_vals), color=COLORS["red"], linestyle="--", linewidth=1,
                label=f"Mean: {np.mean(r2_vals):.3f}")
    ax2.set_xticks(x)
    ax2.set_xticklabels(subjects, rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("R²")
    ax2.set_title("Per-Subject R²")
    ax2.legend()

    fig.tight_layout()
    _save_figure(fig, "fig7_subject_performance", output_dir, **kwargs)
    return fig
