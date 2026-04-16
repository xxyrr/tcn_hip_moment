#!/usr/bin/env python3
"""
main.py — Unified Pipeline for TCN Hip Moment Estimation
=========================================================

Runs the complete pipeline in a single command:
    1. Preprocess  — load raw CSV data, filter IMU channels, handle NaN gaps,
                     segment into contiguous blocks, save processed .npz files.
    2. Train       — 20-fold LOSO training with early stopping, gradient
                     clipping, learning-rate scheduling, model checkpointing.
    3. Evaluate    — compute per-fold metrics, generate 7 publication figures,
                     save summary CSV / JSON.

Usage
-----
    # Full pipeline (preprocess → train → evaluate)
    python main.py --config config/config.yaml

    # Skip preprocessing if data/processed/ already exists
    python main.py --config config/config.yaml --skip-preprocess

    # Run only specific folds (useful for debugging)
    python main.py --config config/config.yaml --folds 0 1 2

    # Skip evaluation (preprocess + train only)
    python main.py --config config/config.yaml --skip-evaluate

    # Choose GPU
    python main.py --config config/config.yaml --device cuda:0

Architecture Reference (Molinaro et al.)
-----------------------------------------
    Input (14 ch × 186 timesteps @ 200 Hz = 930 ms window)
      → 5 Residual Blocks (dilation 1, 2, 4, 8, 16)
      → Features at last timestep
      → Fully-Connected (50 → 1)
      → Output: instantaneous hip moment (Nm/kg)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


import pandas as pd
# ── Project paths ─────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("main")


# =============================================================================
# STAGE 1 — PREPROCESSING
# =============================================================================

def load_subject_segments(
    processed_dir: Path,
    subject: str,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray | None]]:
    """Load preprocessed segments for one subject from .npz file.

    Returns
    -------
    exo_segments : list of ndarray, each shape (L_i, 14)
    moment_segments : list of ndarray, each shape (L_i,)
    gp_segments : list of (ndarray or None), each shape (L_i, 2)
    """
    path = processed_dir / subject / "segments.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Preprocessed data not found at {path}. "
            f"Re-run without --skip-preprocess."
        )
    data = np.load(path, allow_pickle=False)
    n_seg = int(data["n_segments"][0])

    exo = [data[f"exo_{i}"] for i in range(n_seg)]
    mom = [data[f"moment_{i}"] for i in range(n_seg)]
    gp = [data[f"gp_{i}"] if f"gp_{i}" in data else None for i in range(n_seg)]
    return exo, mom, gp


def save_subject_data(output_dir: Path, subject: str, result: dict) -> None:
    """Save processed segments for one subject as a compressed .npz file."""
    subj_dir = output_dir / subject
    subj_dir.mkdir(parents=True, exist_ok=True)

    save_dict = {}
    for i, seg in enumerate(result["exo_segments"]):
        save_dict[f"exo_{i}"] = seg
    for i, seg in enumerate(result["moment_segments"]):
        save_dict[f"moment_{i}"] = seg
    for i, seg in enumerate(result["gp_segments"]):
        if seg is not None:
            save_dict[f"gp_{i}"] = seg
    save_dict["n_segments"] = np.array([result["n_segments"]])
    save_dict["n_samples"] = np.array([result["n_samples"]])

    np.savez_compressed(subj_dir / "segments.npz", **save_dict)


def run_preprocessing(cfg, project_root: Path) -> None:
    """Stage 1: Load raw CSVs → filter → handle NaN → segment → save .npz.

    For each subject, discovers all LG trials, merges exo.csv + moment.csv +
    gp.csv on the shared ``time`` column, applies a low-pass Butterworth
    filter to raw IMU channels, drops NaN rows, splits into contiguous
    segments, and saves the results.
    """
    from src.preprocessing.data_loader import discover_trials, load_trial
    from src.preprocessing.filtering import filter_imu_columns
    from src.preprocessing.nan_handler import segment_trial_data

    data_root = Path(cfg.data.root)
    output_dir = project_root / "data" / "processed"
    gp_columns = ["gp_hs_l", "gp_to_l"]

    logger.info("=" * 70)
    logger.info("STAGE 1 — PREPROCESSING")
    logger.info("=" * 70)
    logger.info(f"  Data root     : {data_root.resolve()}")
    logger.info(f"  Output dir    : {output_dir.resolve()}")
    logger.info(f"  Subjects      : {len(cfg.data.subjects)}")
    logger.info(f"  Mode filter   : {cfg.data.mode_filter}")

    summary = []

    for subject in cfg.data.subjects:
        trials = discover_trials(data_root, [subject], cfg.data.mode_filter)

        all_exo, all_mom, all_gp = [], [], []
        n_trials = 0

        for subj, trial_path in trials:
            trial = load_trial(
                subj, trial_path,
                cfg.data.input_columns,
                cfg.data.label_column,
                gp_columns,
            )
            if trial is None:
                continue
            n_trials += 1

            # Filter raw IMU channels (skip pre-filtered encoder signals)
            filtered_exo = filter_imu_columns(
                trial.exo,
                skip_columns=cfg.preprocessing.filtering.skip_columns,
                cutoff_hz=cfg.preprocessing.filtering.imu_cutoff_hz,
                fs_hz=cfg.data.sampling_rate_hz,
                order=cfg.preprocessing.filtering.imu_filter_order,
                zero_phase=cfg.preprocessing.filtering.zero_phase,
            )

            # Segment into contiguous blocks (handles NaN gaps)
            segments = segment_trial_data(
                filtered_exo, trial.moment, trial.gait_phase,
                min_segment_length=cfg.preprocessing.nan_handling.min_segment_length,
            )
            for e, m, g in segments:
                all_exo.append(e)
                all_mom.append(m)
                all_gp.append(g)

        total_samples = sum(s.shape[0] for s in all_exo) if all_exo else 0
        result = {
            "exo_segments": all_exo,
            "moment_segments": all_mom,
            "gp_segments": all_gp,
            "n_segments": len(all_exo),
            "n_samples": total_samples,
        }
        save_subject_data(output_dir, subject, result)
        summary.append((subject, n_trials, len(all_exo), total_samples))

    # Print summary table
    logger.info("")
    logger.info(f"  {'Subject':<10} {'Trials':>8} {'Segments':>10} {'Samples':>12}")
    logger.info(f"  {'-'*42}")
    for subj, nt, ns, nsamp in summary:
        logger.info(f"  {subj:<10} {nt:>8} {ns:>10} {nsamp:>12,}")
    total = sum(s[3] for s in summary)
    logger.info(f"  {'-'*42}")
    logger.info(f"  {'TOTAL':<10} {'':>8} {'':>10} {total:>12,}")
    logger.info("")


# =============================================================================
# STAGE 2 — TRAINING (20-fold LOSO)
# =============================================================================

def prepare_fold_data(
    processed_dir: Path,
    train_subjects: list[str],
    val_subjects: list[str],
    test_subject: str,
    window_size: int,
    stride: int,
    fold_idx: int,
    results_dir: Path,
):
    """Load, normalize, window data for one fold. Returns 3 Datasets + stats."""
    from src.preprocessing.normalization import (
        compute_channel_stats, normalize, save_norm_stats,
    )
    from src.preprocessing.windowing import create_windows_from_segments
    from src.preprocessing.dataset import HipMomentDataset

    def load_multi(subjects):
        all_e, all_m, all_g = [], [], []
        for s in subjects:
            e, m, g = load_subject_segments(processed_dir, s)
            all_e.extend(e); all_m.extend(m); all_g.extend(g)
        return all_e, all_m, all_g

    train_exo, train_mom, train_gp = load_multi(train_subjects)
    val_exo, val_mom, val_gp       = load_multi(val_subjects)
    test_exo, test_mom, test_gp    = load_subject_segments(processed_dir, test_subject)

    # Normalization stats from training data only
    norm_stats = compute_channel_stats(train_exo)
    save_norm_stats(
        norm_stats,
        results_dir / "models" / f"norm_stats_fold{fold_idx:02d}.npz",
    )

    def normalize_and_window(exo_segs, mom_segs, gp_segs):
        normalized = []
        for e, m, g in zip(exo_segs, mom_segs, gp_segs):
            e_n = normalize(e, norm_stats).astype(np.float32)
            normalized.append((e_n, m.astype(np.float32), g))
        return create_windows_from_segments(normalized, window_size, stride)

    X_tr, y_tr, gp_tr = normalize_and_window(train_exo, train_mom, train_gp)
    X_va, y_va, gp_va = normalize_and_window(val_exo,   val_mom,   val_gp)
    X_te, y_te, gp_te = normalize_and_window(test_exo,  test_mom,  test_gp)

    logger.info(
        f"  Fold {fold_idx:02d} sizes — "
        f"Train: {X_tr.shape[0]:,}  Val: {X_va.shape[0]:,}  Test: {X_te.shape[0]:,}"
    )

    return (
        HipMomentDataset(X_tr, y_tr, gp_tr),
        HipMomentDataset(X_va, y_va, gp_va),
        HipMomentDataset(X_te, y_te, gp_te),
        norm_stats,
    )


def train_single_fold(cfg, split, processed_dir, results_dir, device):
    """Train one LOSO fold end-to-end. Returns a FoldResult."""
    import torch
    import torch.nn as nn
    from torch.optim import Adam
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from src.preprocessing.dataset import create_dataloader
    from src.model.tcn import HipMomentTCN
    from src.training.trainer import Trainer, EarlyStopping
    from src.training.loso import FoldResult
    from src.utils.logging_utils import TrainingLogger
    from src.evaluation.metrics import compute_all_metrics

    fold_idx = split.fold_idx

    logger.info(f"\n  {'─'*60}")
    logger.info(f"  FOLD {fold_idx:02d} — test={split.test_subject}  "
                f"val={split.val_subjects}")
    logger.info(f"  {'─'*60}")

    # ── Data ──────────────────────────────────────────────────────────────
    train_ds, val_ds, test_ds, _ = prepare_fold_data(
        processed_dir, split.train_subjects, split.val_subjects,
        split.test_subject, cfg.preprocessing.window_size_samples,
        cfg.preprocessing.window_stride_samples, fold_idx, results_dir,
    )

    mk_loader = lambda ds, shuffle: create_dataloader(
        ds, batch_size=cfg.training.batch_size, shuffle=shuffle,
        num_workers=cfg.training.num_workers, pin_memory=cfg.training.pin_memory,
    )
    train_loader = mk_loader(train_ds, True)
    val_loader   = mk_loader(val_ds,   False)
    test_loader  = mk_loader(test_ds,  False)

    # ── Model ─────────────────────────────────────────────────────────────
    model = HipMomentTCN(
        n_inputs=cfg.model.n_input_channels,
        n_channels=cfg.model.channel_size,
        kernel_size=cfg.model.kernel_size,
        dilations=cfg.model.dilations,
        dropout=cfg.model.dropout,
        output_size=cfg.model.output_size,
    )
    if fold_idx == 0:
        logger.info("\n" + model.summary() + "\n")

    # ── Optimizer / scheduler / loss ──────────────────────────────────────
    optimizer = Adam(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min",
        factor=cfg.training.scheduler.factor,
        patience=cfg.training.scheduler.patience,
        min_lr=cfg.training.scheduler.min_lr,
    )
    criterion = nn.MSELoss()

    # ── Trainer ───────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model, optimizer=optimizer, scheduler=scheduler,
        criterion=criterion, device=device,
        gradient_clip_norm=cfg.training.gradient_clip_norm,
        checkpoint_dir=results_dir / "models",
    )
    train_logger = TrainingLogger(
        log_dir=results_dir / "logs" / f"fold{fold_idx:02d}",
        csv_path=results_dir / "logs" / f"fold{fold_idx:02d}_log.csv",
    )
    early_stopping = EarlyStopping(
        patience=cfg.training.early_stopping.patience,
        min_delta=cfg.training.early_stopping.min_delta,
    )

    # ── Fit ────────────────────────────────────────────────────────────────
    history = trainer.fit(
        train_loader=train_loader, val_loader=val_loader,
        max_epochs=cfg.training.max_epochs, fold_idx=fold_idx,
        early_stopping=early_stopping,
        logger_callback=lambda ep, m: train_logger.log(ep, m),
    )
    train_logger.close()

    # ── Predict on held-out test subject ──────────────────────────────────
    predictions, targets, gait_phases = trainer.predict(test_loader)

    pred_path = results_dir / "predictions" / f"pred_fold{fold_idx:02d}.npz"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    save_kw = {"predictions": predictions, "targets": targets,
               "test_subject": np.array([split.test_subject])}
    if gait_phases is not None:
        save_kw["gait_phases"] = gait_phases
    np.savez_compressed(pred_path, **save_kw)

    # ── Metrics ───────────────────────────────────────────────────────────
    metrics = compute_all_metrics(targets, predictions)
    logger.info(
        f"  → Fold {fold_idx:02d} ({split.test_subject}):  "
        + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items())
    )

    return FoldResult(
        fold_idx=fold_idx,
        test_subject=split.test_subject,
        best_epoch=history["best_epoch"],
        best_val_loss=history["best_val_loss"],
        train_history=history["train_history"],
        val_history=history["val_history"],
        metrics=metrics,
    )


def run_training(cfg, project_root: Path, device_str: str | None, folds: list[int] | None):
    """Stage 2: 20-fold LOSO training loop."""
    import torch
    from src.utils.reproducibility import set_seed
    from src.training.loso import generate_loso_splits
    from src.evaluation.metrics import format_metrics_table

    logger.info("=" * 70)
    logger.info("STAGE 2 — TRAINING (LOSO)")
    logger.info("=" * 70)

    # Device selection with detailed diagnostics
    if device_str:
        device = torch.device(device_str)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    logger.info(f"  Device: {device}")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        _props = torch.cuda.get_device_properties(device)
        gpu_mem  = getattr(_props, "total_memory", getattr(_props, "total_mem", 0)) / (1024**3)
        logger.info(f"  ✓ GPU ENABLED — {gpu_name}  ({gpu_mem:.1f} GB)")
        logger.info(f"    CUDA version : {torch.version.cuda}")
        logger.info(f"    cuDNN version: {torch.backends.cudnn.version()}")
        logger.info(f"    GPU count    : {torch.cuda.device_count()}")
    else:
        logger.warning("  ✗ GPU NOT AVAILABLE — training will run on CPU (much slower)")
        if not torch.cuda.is_available():
            logger.warning("    Reason: torch.cuda.is_available() = False")
            logger.warning("    Check: CUDA toolkit installed? NVIDIA driver loaded?")
            logger.warning("    Check: PyTorch installed with CUDA support?")
            logger.warning("           Run: python -c \"import torch; print(torch.__version__)\"")
        else:
            logger.info("    Reason: --device cpu was specified explicitly")

    processed_dir = project_root / "data" / "processed"
    results_dir   = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Generate LOSO fold definitions
    splits = generate_loso_splits(
        cfg.data.subjects,
        n_val_subjects=cfg.cv.n_val_subjects,
        seed=cfg.cv.seed,
    )
    if folds is not None:
        splits = [s for s in splits if s.fold_idx in folds]
        logger.info(f"  Running {len(splits)} selected folds: {folds}")
    else:
        logger.info(f"  Running all {len(splits)} folds")

    # Train each fold
    fold_results = []
    for split in splits:
        set_seed(cfg.seed + split.fold_idx, cfg.deterministic)
        result = train_single_fold(cfg, split, processed_dir, results_dir, device)
        fold_results.append(result)

    # Save aggregated results
    if fold_results:
        metrics_list   = [r.metrics for r in fold_results]
        subjects_list  = [r.test_subject for r in fold_results]

        # CSV
        metrics_df = pd.DataFrame(metrics_list)
        metrics_df.insert(0, "subject", subjects_list)
        csv_path = results_dir / "metrics" / "fold_metrics.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(csv_path, index=False)

        # Training histories for the evaluation stage
        hist_dict = {}
        for i, r in enumerate(fold_results):
            hist_dict[f"train_{i}"] = r.train_history
            hist_dict[f"val_{i}"]   = r.val_history
        hist_dict["n_folds"] = np.array([len(fold_results)])
        np.savez_compressed(results_dir / "metrics" / "training_histories.npz", **hist_dict)

        # Summary table
        logger.info("\n" + format_metrics_table(metrics_list, subjects_list))

    logger.info("")
    return fold_results


# =============================================================================
# STAGE 3 — EVALUATION & VISUALIZATION
# =============================================================================

def load_all_predictions(results_dir: Path, subjects: list[str]) -> list[dict]:
    """Load .npz prediction files for all available folds."""
    pred_dir = results_dir / "predictions"
    fold_data = []
    for fold_idx, subject in enumerate(subjects):
        path = pred_dir / f"pred_fold{fold_idx:02d}.npz"
        if not path.exists():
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
    return fold_data


def load_training_histories(results_dir: Path) -> list[dict]:
    """Load loss histories saved during training."""
    path = results_dir / "metrics" / "training_histories.npz"
    if not path.exists():
        return []
    data = np.load(path, allow_pickle=False)
    n = int(data["n_folds"][0])
    histories = []
    for i in range(n):
        tk, vk = f"train_{i}", f"val_{i}"
        if tk in data and vk in data:
            histories.append({
                "train_history": data[tk].tolist(),
                "val_history":   data[vk].tolist(),
            })
    return histories


def run_evaluation(cfg, project_root: Path) -> None:
    """Stage 3: Compute metrics & generate all 7 publication figures."""
    from src.evaluation.metrics import (
        compute_all_metrics, aggregate_metrics, format_metrics_table,
    )
    from src.evaluation.gait_cycle import compute_gait_cycle_averages
    from src.evaluation.visualization import (
        plot_time_series, plot_scatter, plot_bland_altman,
        plot_error_distribution, plot_gait_cycle_average,
        plot_training_curves, plot_subject_performance,
    )

    logger.info("=" * 70)
    logger.info("STAGE 3 — EVALUATION & VISUALIZATION")
    logger.info("=" * 70)

    results_dir = project_root / "results"
    fig_dir = Path(cfg.evaluation.figures.output_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_kw = {"formats": cfg.evaluation.figures.formats,
              "dpi": cfg.evaluation.figures.dpi}

    # ── Load predictions ──────────────────────────────────────────────────
    fold_data = load_all_predictions(results_dir, cfg.data.subjects)
    if not fold_data:
        logger.error("No prediction files found. Run training first.")
        return

    logger.info(f"  Loaded predictions for {len(fold_data)} folds")

    # ── Per-fold metrics ──────────────────────────────────────────────────
    per_fold_metrics, subjects = [], []
    for fd in fold_data:
        per_fold_metrics.append(compute_all_metrics(fd["targets"], fd["predictions"]))
        subjects.append(fd["test_subject"])

    logger.info("\n" + format_metrics_table(per_fold_metrics, subjects))

    # Save metrics
    metrics_dir = results_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(per_fold_metrics)
    df.insert(0, "subject", subjects)
    df.to_csv(metrics_dir / "evaluation_summary.csv", index=False)

    agg = aggregate_metrics(per_fold_metrics)
    with open(metrics_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump({"per_subject": per_fold_metrics, "aggregate": agg,
                    "subjects": subjects}, f, indent=2)

    # ── Aggregate arrays ──────────────────────────────────────────────────
    all_preds   = np.concatenate([fd["predictions"] for fd in fold_data])
    all_targets = np.concatenate([fd["targets"]     for fd in fold_data])
    all_subj_id = np.concatenate([
        np.full(len(fd["predictions"]), fd["test_subject"]) for fd in fold_data
    ])

    # ── Figure 1: Time Series (first 3 subjects) ─────────────────────────
    logger.info("  Generating Figure 1: Time Series …")
    for fd in fold_data[:3]:
        plot_time_series(
            fd["targets"], fd["predictions"],
            fs=cfg.data.sampling_rate_hz,
            subject_label=fd["test_subject"],
            output_dir=fig_dir, **fig_kw,
        )

    # ── Figure 2: Scatter Plot ────────────────────────────────────────────
    logger.info("  Generating Figure 2: Scatter Plot …")
    plot_scatter(all_targets, all_preds, subject_ids=all_subj_id,
                 output_dir=fig_dir, **fig_kw)

    # ── Figure 3: Bland-Altman ────────────────────────────────────────────
    logger.info("  Generating Figure 3: Bland-Altman …")
    plot_bland_altman(all_targets, all_preds, output_dir=fig_dir, **fig_kw)

    # ── Figure 4: Error Distribution ──────────────────────────────────────
    logger.info("  Generating Figure 4: Error Distribution …")
    plot_error_distribution(all_targets, all_preds, output_dir=fig_dir, **fig_kw)

    # ── Figure 5: Gait-Cycle-Averaged Curves ──────────────────────────────
    if cfg.evaluation.gait_cycle.enabled:
        logger.info("  Generating Figure 5: Gait-Cycle Average …")
        all_gp = []
        for fd in fold_data:
            if "gait_phases" in fd:
                all_gp.append(fd["gait_phases"][:, 0])   # gp_hs_l
            else:
                all_gp.append(np.full(len(fd["predictions"]), np.nan))
        gc = compute_gait_cycle_averages(
            all_targets, all_preds, np.concatenate(all_gp),
            min_cycle_samples=cfg.evaluation.gait_cycle.min_cycle_samples,
            max_cycle_samples=cfg.evaluation.gait_cycle.max_cycle_samples,
        )
        plot_gait_cycle_average(gc, output_dir=fig_dir, **fig_kw)
        logger.info(f"    {gc['n_cycles']} gait cycles analyzed")

    # ── Figure 6: Training Curves ─────────────────────────────────────────
    logger.info("  Generating Figure 6: Training Curves …")
    histories = load_training_histories(results_dir)
    if histories:
        plot_training_curves(histories, output_dir=fig_dir, **fig_kw)

    # ── Figure 7: Cross-Subject Performance ───────────────────────────────
    logger.info("  Generating Figure 7: Cross-Subject Performance …")
    plot_subject_performance(per_fold_metrics, subjects,
                             output_dir=fig_dir, **fig_kw)

    logger.info(f"\n  All figures saved to {fig_dir.resolve()}")
    logger.info("")


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="TCN Hip Moment Estimation — Unified Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python main.py                                 # full pipeline
  python main.py --skip-preprocess               # reuse processed data
  python main.py --folds 0 1 2                   # debug on 3 folds
  python main.py --skip-preprocess --skip-train   # evaluation only
  python main.py --device cuda:1                 # select GPU
        """,
    )
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to YAML configuration file (default: config/config.yaml)",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Compute device, e.g. cuda:0 or cpu (default: auto-detect)",
    )
    parser.add_argument(
        "--folds", type=int, nargs="*", default=None,
        help="Run only these LOSO fold indices (default: all 20)",
    )
    parser.add_argument(
        "--skip-preprocess", action="store_true",
        help="Skip Stage 1 (reuse existing data/processed/)",
    )
    parser.add_argument(
        "--skip-train", action="store_true",
        help="Skip Stage 2 (reuse existing results/predictions/)",
    )
    parser.add_argument(
        "--skip-evaluate", action="store_true",
        help="Skip Stage 3 (no figures or metric summaries)",
    )
    args = parser.parse_args()

    # ── Load config ───────────────────────────────────────────────────────
    from src.utils.config import load_config
    cfg = load_config(args.config)

    logger.info("╔══════════════════════════════════════════════════════════════════╗")
    logger.info("║   TCN Hip Moment Estimation — Unified Pipeline                  ║")
    logger.info("║   Molinaro et al. Dataset  |  Phase 3+4  |  Left Leg  |  LG     ║")
    logger.info("╚══════════════════════════════════════════════════════════════════╝")
    logger.info(f"  Config       : {args.config}")
    logger.info(f"  Subjects     : {len(cfg.data.subjects)} (AB15–AB34)")
    logger.info(f"  Preprocess   : {'SKIP' if args.skip_preprocess else 'RUN'}")
    logger.info(f"  Train        : {'SKIP' if args.skip_train else 'RUN'}")
    logger.info(f"  Evaluate     : {'SKIP' if args.skip_evaluate else 'RUN'}")
    logger.info(f"  Folds        : {args.folds if args.folds else 'all 20'}")

    # Early GPU availability check (before any stage runs)
    try:
        import torch
        _cuda_ok = torch.cuda.is_available()
        if _cuda_ok:
            _gpu = torch.cuda.get_device_name(0)
            _props = torch.cuda.get_device_properties(0)
            _mem = getattr(_props, "total_memory", getattr(_props, "total_mem", 0)) / (1024**3)
            logger.info(f"  GPU          : ✓ {_gpu} ({_mem:.1f} GB)")
        else:
            logger.info(f"  GPU          : ✗ Not available — will use CPU")
        logger.info(f"  PyTorch      : {torch.__version__}")
    except ImportError:
        logger.info(f"  GPU          : ✗ PyTorch not installed")

    logger.info("")

    t_start = time.time()

    # ── Stage 1: Preprocessing ────────────────────────────────────────────
    if not args.skip_preprocess:
        from src.utils.reproducibility import set_seed
        set_seed(cfg.seed, cfg.deterministic)
        run_preprocessing(cfg, PROJECT_ROOT)
    else:
        logger.info("Stage 1 (Preprocessing) — SKIPPED\n")

    # ── Stage 2: Training ─────────────────────────────────────────────────
    if not args.skip_train:
        run_training(cfg, PROJECT_ROOT, args.device, args.folds)
    else:
        logger.info("Stage 2 (Training) — SKIPPED\n")

    # ── Stage 3: Evaluation ───────────────────────────────────────────────
    if not args.skip_evaluate:
        run_evaluation(cfg, PROJECT_ROOT)
    else:
        logger.info("Stage 3 (Evaluation) — SKIPPED\n")

    # ── Done ──────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)
    logger.info("═" * 70)
    logger.info(f"  Pipeline complete.  Total time: {hours:02d}h {minutes:02d}m {seconds:02d}s")
    logger.info("═" * 70)


if __name__ == "__main__":
    main()
