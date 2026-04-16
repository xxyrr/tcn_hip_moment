#!/usr/bin/env python3
"""
scripts/03_evaluate.py
Load trained models, compute metrics, and generate all 7 publication figures.

Usage:
    python scripts/03_evaluate.py --config config/config.yaml

Requires:
    - Completed training (scripts/02_train.py)
    - Prediction files in results/predictions/

Output:
    results/figures/fig1_time_series_*.{png,svg,pdf}
    results/figures/fig2_scatter.{png,svg,pdf}
    results/figures/fig3_bland_altman.{png,svg,pdf}
    results/figures/fig4_error_distribution.{png,svg,pdf}
    results/figures/fig5_gait_cycle_average.{png,svg,pdf}
    results/figures/fig6_training_curves.{png,svg,pdf}
    results/figures/fig7_subject_performance.{png,svg,pdf}
    results/metrics/evaluation_summary.csv
    results/metrics/evaluation_summary.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.evaluation.metrics import (
    compute_all_metrics,
    aggregate_metrics,
    format_metrics_table,
)
from src.evaluation.gait_cycle import compute_gait_cycle_averages
from src.evaluation.visualization import (
    plot_time_series,
    plot_scatter,
    plot_bland_altman,
    plot_error_distribution,
    plot_gait_cycle_average,
    plot_training_curves,
    plot_subject_performance,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_all_predictions(
    results_dir: Path,
    subjects: list[str],
) -> list[dict]:
    """Load prediction files for all folds.

    Returns
    -------
    list of dict, each with keys:
        predictions, targets, test_subject, gait_phases (optional)
    """
    pred_dir = results_dir / "predictions"
    fold_data = []

    for fold_idx, subject in enumerate(subjects):
        path = pred_dir / f"pred_fold{fold_idx:02d}.npz"
        if not path.exists():
            logger.warning(f"Prediction file not found: {path}")
            continue

        data = np.load(path, allow_pickle=False)
        entry = {
            "fold_idx": fold_idx,
            "test_subject": str(data["test_subject"][0]),
            "predictions": data["predictions"],
            "targets": data["targets"],
        }
        if "gait_phases" in data:
            entry["gait_phases"] = data["gait_phases"]
        fold_data.append(entry)

    logger.info(f"Loaded predictions for {len(fold_data)} folds")
    return fold_data


def load_training_histories(results_dir: Path) -> list[dict]:
    """Load training/validation loss histories."""
    path = results_dir / "metrics" / "training_histories.npz"
    if not path.exists():
        logger.warning("Training histories not found")
        return []

    data = np.load(path, allow_pickle=False)
    n_folds = int(data["n_folds"][0])

    histories = []
    for i in range(n_folds):
        train_key = f"train_{i}"
        val_key = f"val_{i}"
        if train_key in data and val_key in data:
            histories.append({
                "train_history": data[train_key].tolist(),
                "val_history": data[val_key].tolist(),
            })

    return histories


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained models")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = PROJECT_ROOT / "results"
    fig_dir = Path(cfg.evaluation.figures.output_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_kwargs = {
        "formats": cfg.evaluation.figures.formats,
        "dpi": cfg.evaluation.figures.dpi,
    }

    # ── Load all predictions ──────────────────────────────────────────────
    fold_data = load_all_predictions(results_dir, cfg.data.subjects)

    if not fold_data:
        logger.error("No prediction data found. Run 02_train.py first.")
        return

    # ── Per-fold metrics ──────────────────────────────────────────────────
    per_fold_metrics = []
    subjects = []

    for fd in fold_data:
        metrics = compute_all_metrics(fd["targets"], fd["predictions"])
        per_fold_metrics.append(metrics)
        subjects.append(fd["test_subject"])

    # Print summary
    logger.info("\n" + format_metrics_table(per_fold_metrics, subjects))

    # Save metrics
    metrics_dir = results_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(per_fold_metrics)
    metrics_df.insert(0, "subject", subjects)
    metrics_df.to_csv(metrics_dir / "evaluation_summary.csv", index=False)

    agg = aggregate_metrics(per_fold_metrics)
    with open(metrics_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump({"per_subject": per_fold_metrics, "aggregate": agg, "subjects": subjects}, f, indent=2)

    # ── Concatenate all predictions for aggregate figures ──────────────────
    all_preds = np.concatenate([fd["predictions"] for fd in fold_data])
    all_targets = np.concatenate([fd["targets"] for fd in fold_data])
    all_subject_ids = np.concatenate([
        np.full(len(fd["predictions"]), fd["test_subject"])
        for fd in fold_data
    ])

    # ── Figure 1: Time Series (2-3 representative subjects) ──────────────
    logger.info("Generating Figure 1: Time Series...")
    for fd in fold_data[:3]:  # First 3 subjects
        plot_time_series(
            fd["targets"], fd["predictions"],
            fs=cfg.data.sampling_rate_hz,
            subject_label=fd["test_subject"],
            output_dir=fig_dir,
            **fig_kwargs,
        )

    # ── Figure 2: Scatter Plot ────────────────────────────────────────────
    logger.info("Generating Figure 2: Scatter Plot...")
    plot_scatter(
        all_targets, all_preds,
        subject_ids=all_subject_ids,
        output_dir=fig_dir,
        **fig_kwargs,
    )

    # ── Figure 3: Bland-Altman ────────────────────────────────────────────
    logger.info("Generating Figure 3: Bland-Altman Plot...")
    plot_bland_altman(
        all_targets, all_preds,
        output_dir=fig_dir,
        **fig_kwargs,
    )

    # ── Figure 4: Error Distribution ──────────────────────────────────────
    logger.info("Generating Figure 4: Error Distribution...")
    plot_error_distribution(
        all_targets, all_preds,
        output_dir=fig_dir,
        **fig_kwargs,
    )

    # ── Figure 5: Gait-Cycle-Averaged Curves ──────────────────────────────
    if cfg.evaluation.gait_cycle.enabled:
        logger.info("Generating Figure 5: Gait-Cycle Average...")

        all_gp = []
        for fd in fold_data:
            if "gait_phases" in fd:
                all_gp.append(fd["gait_phases"][:, 0])  # gp_hs_l
            else:
                all_gp.append(np.full(len(fd["predictions"]), np.nan))

        all_gp_concat = np.concatenate(all_gp)

        gc_results = compute_gait_cycle_averages(
            all_targets,
            all_preds,
            all_gp_concat,
            min_cycle_samples=cfg.evaluation.gait_cycle.min_cycle_samples,
            max_cycle_samples=cfg.evaluation.gait_cycle.max_cycle_samples,
        )

        plot_gait_cycle_average(
            gc_results,
            output_dir=fig_dir,
            **fig_kwargs,
        )
        logger.info(f"  → {gc_results['n_cycles']} gait cycles analyzed")

    # ── Figure 6: Training Curves ─────────────────────────────────────────
    logger.info("Generating Figure 6: Training Curves...")
    histories = load_training_histories(results_dir)
    if histories:
        plot_training_curves(
            histories,
            output_dir=fig_dir,
            **fig_kwargs,
        )

    # ── Figure 7: Cross-Subject Performance ───────────────────────────────
    logger.info("Generating Figure 7: Cross-Subject Performance...")
    plot_subject_performance(
        per_fold_metrics,
        subjects,
        output_dir=fig_dir,
        **fig_kwargs,
    )

    logger.info(f"\nAll figures saved to {fig_dir}")
    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
