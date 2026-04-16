# src/preprocessing/__init__.py
"""Signal preprocessing: data loading, filtering, NaN handling, normalization, windowing."""

from .data_loader import TrialData, discover_trials, load_trial, load_subject_data
from .filtering import filter_imu_columns, apply_lowpass_filter
from .nan_handler import segment_trial_data, find_contiguous_segments
from .normalization import (
    NormStats,
    compute_channel_stats,
    normalize,
    denormalize,
    save_norm_stats,
    load_norm_stats,
)
from .windowing import create_windows_from_segments

# HipMomentDataset and create_dataloader require torch — import them
# explicitly where needed or via: from src.preprocessing.dataset import ...

__all__ = [
    "TrialData",
    "discover_trials",
    "load_trial",
    "load_subject_data",
    "filter_imu_columns",
    "apply_lowpass_filter",
    "segment_trial_data",
    "find_contiguous_segments",
    "NormStats",
    "compute_channel_stats",
    "normalize",
    "denormalize",
    "save_norm_stats",
    "load_norm_stats",
    "create_windows_from_segments",
]
