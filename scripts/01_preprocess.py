#!/usr/bin/env python3
"""
scripts/01_preprocess.py
Run the full preprocessing pipeline: load raw data, filter IMU channels,
handle NaN gaps, and save processed per-subject data as .npz files.

Usage:
    python scripts/01_preprocess.py --config config/config.yaml

Output:
    data/processed/{subject}/segments.npz
        For each subject, a compressed archive containing:
        - exo_segments: list of (L_i, 14) arrays (filtered sensor data)
        - moment_segments: list of (L_i,) arrays (ground-truth moments)
        - gp_segments: list of (L_i, 2) arrays (gait phase data)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.reproducibility import set_seed
from src.preprocessing.data_loader import discover_trials, load_trial
from src.preprocessing.filtering import filter_imu_columns
from src.preprocessing.nan_handler import segment_trial_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def preprocess_subject(
    data_root: Path,
    subject: str,
    cfg,
) -> dict:
    """Run preprocessing for a single subject.

    Returns
    -------
    dict with keys: exo_segments, moment_segments, gp_segments, n_trials, n_segments, n_samples
    """
    trials = discover_trials(data_root, [subject], cfg.data.mode_filter)

    all_exo_segments = []
    all_moment_segments = []
    all_gp_segments = []
    n_trials_loaded = 0

    gp_columns = ["gp_hs_l", "gp_to_l"]

    for subj, trial_path in trials:
        trial = load_trial(
            subj,
            trial_path,
            cfg.data.input_columns,
            cfg.data.label_column,
            gp_columns,
        )
        if trial is None:
            continue

        n_trials_loaded += 1

        # Filter IMU channels (skip pre-filtered ones)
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
            filtered_exo,
            trial.moment,
            trial.gait_phase,
            min_segment_length=cfg.preprocessing.nan_handling.min_segment_length,
        )

        for exo_seg, moment_seg, gp_seg in segments:
            all_exo_segments.append(exo_seg)
            all_moment_segments.append(moment_seg)
            all_gp_segments.append(gp_seg)

    total_samples = sum(s.shape[0] for s in all_exo_segments)
    logger.info(
        f"Subject {subject}: {n_trials_loaded} trials → "
        f"{len(all_exo_segments)} segments, {total_samples:,} samples"
    )

    return {
        "exo_segments": all_exo_segments,
        "moment_segments": all_moment_segments,
        "gp_segments": all_gp_segments,
        "n_trials": n_trials_loaded,
        "n_segments": len(all_exo_segments),
        "n_samples": total_samples,
    }


def save_subject_data(
    output_dir: Path,
    subject: str,
    data: dict,
) -> None:
    """Save processed segments for one subject as a .npz file."""
    subject_dir = output_dir / subject
    subject_dir.mkdir(parents=True, exist_ok=True)

    # Save as lists of variable-length arrays using np.savez
    save_dict = {
        f"exo_{i}": seg for i, seg in enumerate(data["exo_segments"])
    }
    save_dict.update({
        f"moment_{i}": seg for i, seg in enumerate(data["moment_segments"])
    })
    for i, seg in enumerate(data["gp_segments"]):
        if seg is not None:
            save_dict[f"gp_{i}"] = seg

    save_dict["n_segments"] = np.array([data["n_segments"]])
    save_dict["n_samples"] = np.array([data["n_samples"]])

    np.savez_compressed(subject_dir / "segments.npz", **save_dict)
    logger.info(f"Saved processed data for {subject}")


def load_subject_segments(
    processed_dir: Path,
    subject: str,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Load processed segments for one subject from .npz file.

    Returns
    -------
    exo_segments, moment_segments, gp_segments
    """
    path = processed_dir / subject / "segments.npz"
    data = np.load(path, allow_pickle=False)

    n_segments = int(data["n_segments"][0])
    exo_segments = [data[f"exo_{i}"] for i in range(n_segments)]
    moment_segments = [data[f"moment_{i}"] for i in range(n_segments)]
    gp_segments = []
    for i in range(n_segments):
        key = f"gp_{i}"
        gp_segments.append(data[key] if key in data else None)

    return exo_segments, moment_segments, gp_segments


def main():
    parser = argparse.ArgumentParser(description="Preprocess exoskeleton data")
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to configuration file"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed, cfg.deterministic)

    data_root = Path(cfg.data.root)
    output_dir = PROJECT_ROOT / "data" / "processed"

    logger.info(f"Data root: {data_root}")
    logger.info(f"Output dir: {output_dir}")
    logger.info(f"Subjects: {cfg.data.subjects}")
    logger.info(f"Mode filter: {cfg.data.mode_filter}")

    summary = []

    for subject in cfg.data.subjects:
        data = preprocess_subject(data_root, subject, cfg)
        save_subject_data(output_dir, subject, data)
        summary.append((subject, data["n_trials"], data["n_segments"], data["n_samples"]))

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("PREPROCESSING SUMMARY")
    logger.info("=" * 60)
    logger.info(f"{'Subject':<10} {'Trials':>8} {'Segments':>10} {'Samples':>12}")
    logger.info("-" * 42)
    for subj, nt, ns, nsamp in summary:
        logger.info(f"{subj:<10} {nt:>8} {ns:>10} {nsamp:>12,}")
    total_samples = sum(s[3] for s in summary)
    logger.info("-" * 42)
    logger.info(f"{'TOTAL':<10} {'':>8} {'':>10} {total_samples:>12,}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
