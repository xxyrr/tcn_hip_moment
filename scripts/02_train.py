#!/usr/bin/env python3
"""
scripts/02_train.py
Run 20-fold Leave-One-Subject-Out (LOSO) training.

Usage:
    python scripts/02_train.py --config config/config.yaml
    python scripts/02_train.py --config config/config.yaml --folds 0 1 2  # specific folds
    python scripts/02_train.py --config config/config.yaml --device cuda:0

Output:
    results/models/model_fold{XX}.pt         — Best model checkpoint per fold
    results/predictions/pred_fold{XX}.npz    — Predictions on test subject
    results/metrics/fold_metrics.csv         — Per-fold metrics
    results/logs/fold{XX}/                   — TensorBoard logs per fold
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.reproducibility import set_seed
from src.utils.logging_utils import TrainingLogger
from src.preprocessing.normalization import (
    compute_channel_stats,
    normalize,
    save_norm_stats,
    NormStats,
)
from src.preprocessing.windowing import create_windows_from_segments
from src.preprocessing.dataset import HipMomentDataset, create_dataloader
from src.model.tcn import HipMomentTCN
from src.training.trainer import Trainer, EarlyStopping
from src.training.loso import generate_loso_splits, FoldResult
from src.evaluation.metrics import compute_all_metrics, format_metrics_table

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_subject_segments(processed_dir: Path, subject: str):
    """Load preprocessed segments for one subject."""
    path = processed_dir / subject / "segments.npz"
    if not path.exists():
        logger.error(f"Preprocessed data not found for {subject} at {path}")
        logger.error("Run scripts/01_preprocess.py first.")
        raise FileNotFoundError(path)

    data = np.load(path, allow_pickle=False)
    n_segments = int(data["n_segments"][0])

    exo_segments = [data[f"exo_{i}"] for i in range(n_segments)]
    moment_segments = [data[f"moment_{i}"] for i in range(n_segments)]
    gp_segments = []
    for i in range(n_segments):
        key = f"gp_{i}"
        gp_segments.append(data[key] if key in data else None)

    return exo_segments, moment_segments, gp_segments


def prepare_fold_data(
    processed_dir: Path,
    train_subjects: list[str],
    val_subjects: list[str],
    test_subject: str,
    window_size: int,
    stride: int,
    fold_idx: int,
    results_dir: Path,
) -> tuple:
    """Load, normalize, and window data for one LOSO fold.

    Returns
    -------
    train_dataset, val_dataset, test_dataset, norm_stats
    """
    # Load segments for each split
    def load_multi(subjects):
        all_exo, all_mom, all_gp = [], [], []
        for s in subjects:
            e, m, g = load_subject_segments(processed_dir, s)
            all_exo.extend(e)
            all_mom.extend(m)
            all_gp.extend(g)
        return all_exo, all_mom, all_gp

    train_exo, train_mom, train_gp = load_multi(train_subjects)
    val_exo, val_mom, val_gp = load_multi(val_subjects)
    test_exo, test_mom, test_gp = load_subject_segments(processed_dir, test_subject)

    # Compute normalization stats from training data only
    norm_stats = compute_channel_stats(train_exo)
    save_norm_stats(norm_stats, results_dir / "models" / f"norm_stats_fold{fold_idx:02d}.npz")

    # Normalize and window each split
    def normalize_and_window(exo_segs, mom_segs, gp_segs, stats):
        normalized = []
        for e, m, g in zip(exo_segs, mom_segs, gp_segs):
            e_norm = normalize(e, stats).astype(np.float32)
            normalized.append((e_norm, m.astype(np.float32), g))
        return create_windows_from_segments(normalized, window_size, stride)

    X_train, y_train, gp_train = normalize_and_window(train_exo, train_mom, train_gp, norm_stats)
    X_val, y_val, gp_val = normalize_and_window(val_exo, val_mom, val_gp, norm_stats)
    X_test, y_test, gp_test = normalize_and_window(test_exo, test_mom, test_gp, norm_stats)

    logger.info(
        f"Fold {fold_idx:02d} data sizes — "
        f"Train: {X_train.shape[0]:,}, Val: {X_val.shape[0]:,}, Test: {X_test.shape[0]:,}"
    )

    train_dataset = HipMomentDataset(X_train, y_train, gp_train)
    val_dataset = HipMomentDataset(X_val, y_val, gp_val)
    test_dataset = HipMomentDataset(X_test, y_test, gp_test)

    return train_dataset, val_dataset, test_dataset, norm_stats


def train_fold(
    cfg,
    fold_idx: int,
    test_subject: str,
    train_subjects: list[str],
    val_subjects: list[str],
    processed_dir: Path,
    results_dir: Path,
    device: torch.device,
) -> FoldResult:
    """Train and evaluate one LOSO fold."""
    logger.info(f"\n{'='*60}")
    logger.info(f"FOLD {fold_idx:02d} — Test subject: {test_subject}")
    logger.info(f"  Val subjects: {val_subjects}")
    logger.info(f"  Train subjects: {len(train_subjects)} subjects")
    logger.info(f"{'='*60}")

    # Prepare data
    train_ds, val_ds, test_ds, norm_stats = prepare_fold_data(
        processed_dir=processed_dir,
        train_subjects=train_subjects,
        val_subjects=val_subjects,
        test_subject=test_subject,
        window_size=cfg.preprocessing.window_size_samples,
        stride=cfg.preprocessing.window_stride_samples,
        fold_idx=fold_idx,
        results_dir=results_dir,
    )

    train_loader = create_dataloader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        pin_memory=cfg.training.pin_memory,
    )
    val_loader = create_dataloader(
        val_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        pin_memory=cfg.training.pin_memory,
    )
    test_loader = create_dataloader(
        test_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        pin_memory=cfg.training.pin_memory,
    )

    # Build model
    model = HipMomentTCN(
        n_inputs=cfg.model.n_input_channels,
        n_channels=cfg.model.channel_size,
        kernel_size=cfg.model.kernel_size,
        dilations=cfg.model.dilations,
        dropout=cfg.model.dropout,
        output_size=cfg.model.output_size,
    )

    if fold_idx == 0:
        logger.info(model.summary())

    # Optimizer and scheduler
    optimizer = Adam(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.training.scheduler.factor,
        patience=cfg.training.scheduler.patience,
        min_lr=cfg.training.scheduler.min_lr,
    )
    criterion = nn.MSELoss()

    # Trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=device,
        gradient_clip_norm=cfg.training.gradient_clip_norm,
        checkpoint_dir=results_dir / "models",
    )

    # Logger
    train_logger = TrainingLogger(
        log_dir=results_dir / "logs" / f"fold{fold_idx:02d}",
        csv_path=results_dir / "logs" / f"fold{fold_idx:02d}_log.csv",
    )

    early_stopping = EarlyStopping(
        patience=cfg.training.early_stopping.patience,
        min_delta=cfg.training.early_stopping.min_delta,
    )

    # Train
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        max_epochs=cfg.training.max_epochs,
        fold_idx=fold_idx,
        early_stopping=early_stopping,
        logger_callback=lambda epoch, m: train_logger.log(epoch, m),
    )
    train_logger.close()

    # Predict on test set
    predictions, targets, gait_phases = trainer.predict(test_loader)

    # Save predictions
    pred_path = results_dir / "predictions" / f"pred_fold{fold_idx:02d}.npz"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    save_dict = {
        "predictions": predictions,
        "targets": targets,
        "test_subject": np.array([test_subject]),
    }
    if gait_phases is not None:
        save_dict["gait_phases"] = gait_phases
    np.savez_compressed(pred_path, **save_dict)

    # Compute metrics
    metrics = compute_all_metrics(targets, predictions)
    logger.info(
        f"Fold {fold_idx:02d} ({test_subject}): "
        + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
    )

    return FoldResult(
        fold_idx=fold_idx,
        test_subject=test_subject,
        best_epoch=history["best_epoch"],
        best_val_loss=history["best_val_loss"],
        train_history=history["train_history"],
        val_history=history["val_history"],
        metrics=metrics,
    )


def main():
    parser = argparse.ArgumentParser(description="LOSO Training")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (e.g., cuda:0, cpu). Auto-detects if not set.")
    parser.add_argument("--folds", type=int, nargs="*", default=None,
                        help="Specific fold indices to run (default: all)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed, cfg.deterministic)

    # Device selection
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")

    processed_dir = PROJECT_ROOT / "data" / "processed"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Generate LOSO splits
    splits = generate_loso_splits(
        cfg.data.subjects,
        n_val_subjects=cfg.cv.n_val_subjects,
        seed=cfg.cv.seed,
    )

    # Filter to specific folds if requested
    if args.folds is not None:
        splits = [s for s in splits if s.fold_idx in args.folds]
        logger.info(f"Running {len(splits)} selected folds: {args.folds}")

    # Run training for each fold
    fold_results = []
    for split in splits:
        set_seed(cfg.seed + split.fold_idx, cfg.deterministic)

        result = train_fold(
            cfg=cfg,
            fold_idx=split.fold_idx,
            test_subject=split.test_subject,
            train_subjects=split.train_subjects,
            val_subjects=split.val_subjects,
            processed_dir=processed_dir,
            results_dir=results_dir,
            device=device,
        )
        fold_results.append(result)

    # Save aggregated metrics
    if fold_results:
        metrics_list = [r.metrics for r in fold_results]
        subjects_list = [r.test_subject for r in fold_results]

        # Save as CSV
        metrics_df = pd.DataFrame(metrics_list)
        metrics_df.insert(0, "subject", subjects_list)
        metrics_csv = results_dir / "metrics" / "fold_metrics.csv"
        metrics_csv.parent.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(metrics_csv, index=False)

        # Print summary table
        logger.info("\n" + format_metrics_table(metrics_list, subjects_list))

        # Save histories for plotting
        histories = [
            {"train_history": r.train_history, "val_history": r.val_history}
            for r in fold_results
        ]
        np.savez_compressed(
            results_dir / "metrics" / "training_histories.npz",
            **{f"train_{i}": h["train_history"] for i, h in enumerate(histories)},
            **{f"val_{i}": h["val_history"] for i, h in enumerate(histories)},
            n_folds=np.array([len(histories)]),
        )

    logger.info("Training complete.")


if __name__ == "__main__":
    main()
