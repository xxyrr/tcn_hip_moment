"""
src/preprocessing/normalization.py
Per-fold z-score normalization with statistics storage.

Normalization statistics (mean and std per channel) are computed exclusively
from training data and saved to disk for reproducibility. Ground-truth
moments are NOT normalized (they remain in Nm/kg).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import numpy as np

logger = logging.getLogger(__name__)


class NormStats(NamedTuple):
    """Channel-wise normalization statistics."""
    mean: np.ndarray   # shape: (n_channels,)
    std: np.ndarray    # shape: (n_channels,)


def compute_channel_stats(
    segments: list[np.ndarray],
    eps: float = 1e-8,
) -> NormStats:
    """Compute per-channel mean and std from a list of data segments.

    Parameters
    ----------
    segments : list of ndarray
        Each element has shape (L_i, n_channels) — the sensor data from one
        contiguous segment. All segments from all training subjects should
        be passed together.
    eps : float
        Minimum std to avoid division by zero.

    Returns
    -------
    NormStats
        Named tuple with ``mean`` and ``std``, each of shape (n_channels,).
    """
    if not segments:
        raise ValueError("No data segments provided for normalization.")

    # Concatenate all segments along the time axis
    all_data = np.concatenate(segments, axis=0)  # (total_T, n_channels)

    mean = np.nanmean(all_data, axis=0)
    std = np.nanstd(all_data, axis=0)

    # Clamp std to avoid division by zero
    std = np.maximum(std, eps)

    logger.info(
        f"Normalization stats computed from {all_data.shape[0]} samples, "
        f"{all_data.shape[1]} channels. "
        f"Mean range: [{mean.min():.4f}, {mean.max():.4f}], "
        f"Std range: [{std.min():.4f}, {std.max():.4f}]"
    )

    return NormStats(mean=mean, std=std)


def normalize(
    data: np.ndarray,
    stats: NormStats,
) -> np.ndarray:
    """Apply z-score normalization using precomputed statistics.

    Parameters
    ----------
    data : ndarray, shape (T, n_channels) or (n_channels,)
        Data to normalize.
    stats : NormStats
        Precomputed mean and std.

    Returns
    -------
    ndarray
        Normalized data with the same shape as input.
    """
    return (data - stats.mean) / stats.std


def denormalize(
    data: np.ndarray,
    stats: NormStats,
) -> np.ndarray:
    """Reverse z-score normalization.

    Parameters
    ----------
    data : ndarray
        Normalized data.
    stats : NormStats
        Original normalization statistics.

    Returns
    -------
    ndarray
        Data in original scale.
    """
    return data * stats.std + stats.mean


def save_norm_stats(stats: NormStats, path: str | Path) -> None:
    """Save normalization statistics to a .npz file.

    Parameters
    ----------
    stats : NormStats
        Statistics to save.
    path : path-like
        Output file path (should end with .npz).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=stats.mean, std=stats.std)
    logger.info(f"Normalization stats saved to {path}")


def load_norm_stats(path: str | Path) -> NormStats:
    """Load normalization statistics from a .npz file.

    Parameters
    ----------
    path : path-like
        Input file path.

    Returns
    -------
    NormStats
    """
    data = np.load(path)
    return NormStats(mean=data["mean"], std=data["std"])
