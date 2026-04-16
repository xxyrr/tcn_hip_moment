#!/usr/bin/env python3
"""
scripts/04_hyperopt.py
Optional hyperparameter optimization using Optuna.

Runs a smaller-scale search (e.g., on 3 LOSO folds) to find optimal
hyperparameters before running the full 20-fold evaluation.

Usage:
    python scripts/04_hyperopt.py --config config/config.yaml --n-trials 50
    python scripts/04_hyperopt.py --config config/config.yaml --n-trials 50 --folds 0 5 10
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import optuna
    from optuna.trial import Trial
except ImportError:
    print("Optuna is required for hyperparameter optimization.")
    print("Install it with: pip install optuna")
    sys.exit(1)

from src.utils.config import load_config
from src.utils.reproducibility import set_seed
from src.preprocessing.normalization import compute_channel_stats, normalize, NormStats
from src.preprocessing.windowing import create_windows_from_segments
from src.preprocessing.dataset import HipMomentDataset, create_dataloader
from src.model.tcn import HipMomentTCN
from src.training.trainer import Trainer, EarlyStopping
from src.training.loso import generate_loso_splits
from scripts._preprocess_helpers import load_subject_segments

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def objective(
    trial: Trial,
    cfg,
    splits: list,
    processed_dir: Path,
    device: torch.device,
) -> float:
    """Optuna objective: average validation loss across selected folds.

    Parameters
    ----------
    trial : optuna.Trial
        Current trial for parameter suggestion.
    cfg : ConfigDict
        Base configuration.
    splits : list of FoldSplit
        LOSO fold definitions to evaluate on.
    processed_dir : Path
        Path to preprocessed data.
    device : torch.device

    Returns
    -------
    float
        Mean validation loss across folds.
    """
    # Suggest hyperparameters
    lr = trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True)
    dropout = trial.suggest_float("dropout", 0.0, 0.3, step=0.05)
    channel_size = trial.suggest_categorical("channel_size", [32, 50, 64, 128])
    kernel_size = trial.suggest_categorical("kernel_size", [3, 4, 5, 7])
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

    val_losses = []

    for split in splits:
        set_seed(cfg.seed + split.fold_idx)

        # Load data
        def load_multi(subjects):
            all_e, all_m, all_g = [], [], []
            for s in subjects:
                e, m, g = load_subject_segments(processed_dir, s)
                all_e.extend(e)
                all_m.extend(m)
                all_g.extend(g)
            return all_e, all_m, all_g

        train_exo, train_mom, train_gp = load_multi(split.train_subjects)
        val_exo, val_mom, val_gp = load_multi(split.val_subjects)

        norm_stats = compute_channel_stats(train_exo)

        def normalize_and_window(exo_segs, mom_segs, gp_segs):
            normalized = []
            for e, m, g in zip(exo_segs, mom_segs, gp_segs):
                e_norm = normalize(e, norm_stats).astype(np.float32)
                normalized.append((e_norm, m.astype(np.float32), g))
            return create_windows_from_segments(
                normalized, cfg.preprocessing.window_size_samples, cfg.preprocessing.window_stride_samples
            )

        X_train, y_train, _ = normalize_and_window(train_exo, train_mom, train_gp)
        X_val, y_val, _ = normalize_and_window(val_exo, val_mom, val_gp)

        train_ds = HipMomentDataset(X_train, y_train)
        val_ds = HipMomentDataset(X_val, y_val)

        train_loader = create_dataloader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = create_dataloader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

        # Build model with trial hyperparameters
        n_blocks = len(cfg.model.dilations)
        dilations = [2**i for i in range(n_blocks)]

        model = HipMomentTCN(
            n_inputs=cfg.model.n_input_channels,
            n_channels=channel_size,
            kernel_size=kernel_size,
            dilations=dilations,
            dropout=dropout,
            output_size=cfg.model.output_size,
        )

        optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.5, min_lr=1e-6)
        criterion = nn.MSELoss()

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=device,
            gradient_clip_norm=cfg.training.gradient_clip_norm,
            checkpoint_dir=PROJECT_ROOT / "results" / "hyperopt_checkpoints",
        )

        # Shorter training for hyperopt
        early_stop = EarlyStopping(patience=10, min_delta=1e-5)
        history = trainer.fit(
            train_loader, val_loader,
            max_epochs=50,  # Reduced for speed
            fold_idx=split.fold_idx,
            early_stopping=early_stop,
        )

        val_losses.append(history["best_val_loss"])

        # Pruning: report intermediate results
        trial.report(np.mean(val_losses), split.fold_idx)
        if trial.should_prune():
            raise optuna.TrialPruned()

    mean_val_loss = float(np.mean(val_losses))
    return mean_val_loss


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter Optimization")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--folds", type=int, nargs="*", default=[0, 5, 10],
                        help="Fold indices to use for evaluation (default: 0, 5, 10)")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    device = torch.device(
        args.device if args.device
        else "cuda:0" if torch.cuda.is_available()
        else "cpu"
    )

    processed_dir = PROJECT_ROOT / "data" / "processed"
    all_splits = generate_loso_splits(cfg.data.subjects, cfg.cv.n_val_subjects, cfg.cv.seed)
    selected_splits = [s for s in all_splits if s.fold_idx in args.folds]

    logger.info(f"Running Optuna with {args.n_trials} trials on folds {args.folds}")

    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        study_name="tcn_hip_moment_hyperopt",
    )

    study.optimize(
        lambda trial: objective(trial, cfg, selected_splits, processed_dir, device),
        n_trials=args.n_trials,
        show_progress_bar=True,
    )

    # Report results
    logger.info("\n" + "=" * 60)
    logger.info("HYPERPARAMETER OPTIMIZATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"Best trial value (mean val loss): {study.best_value:.6f}")
    logger.info(f"Best parameters:")
    for key, value in study.best_params.items():
        logger.info(f"  {key}: {value}")

    # Save results
    results_path = PROJECT_ROOT / "results" / "metrics" / "hyperopt_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_value": study.best_value,
                "best_params": study.best_params,
                "n_trials": len(study.trials),
            },
            f,
            indent=2,
        )

    logger.info(f"\nResults saved to {results_path}")
    logger.info("Update config/config.yaml with the best parameters and re-run 02_train.py")


if __name__ == "__main__":
    import json
    main()
