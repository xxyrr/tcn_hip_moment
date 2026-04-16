"""
src/evaluation/gait_cycle.py
Gait cycle segmentation and per-cycle metrics.

Uses heel-strike-segmented gait phase (gp_hs_l) to identify individual
gait cycles, then computes per-cycle RMSE and generates averaged moment
curves across all cycles (normalized to 0–100% gait cycle).
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.interpolate import interp1d

logger = logging.getLogger(__name__)


def segment_gait_cycles(
    gait_phase: np.ndarray,
    min_cycle_samples: int = 100,
    max_cycle_samples: int = 400,
) -> list[tuple[int, int]]:
    """Identify gait cycle boundaries from heel-strike gait phase.

    A new gait cycle starts where the gait phase resets (decreases
    significantly from near 1 back toward 0).

    Parameters
    ----------
    gait_phase : ndarray, shape (N,)
        Gait phase values (0→1 within each cycle, from gp_hs_l).
    min_cycle_samples : int
        Minimum valid cycle length (reject shorter).
    max_cycle_samples : int
        Maximum valid cycle length (reject longer/anomalous).

    Returns
    -------
    list of (start, end) tuples
        Each tuple defines a gait cycle [start, end) in sample indices.
    """
    if len(gait_phase) == 0:
        return []

    # Find where phase resets: large negative jump (near 1 → near 0)
    phase_diff = np.diff(gait_phase)
    reset_indices = np.where(phase_diff < -0.5)[0] + 1

    # Build cycle boundaries
    boundaries = [0] + list(reset_indices) + [len(gait_phase)]
    cycles = []

    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]
        length = end - start

        if min_cycle_samples <= length <= max_cycle_samples:
            # Verify phase data is not all NaN in this cycle
            cycle_phase = gait_phase[start:end]
            if not np.all(np.isnan(cycle_phase)):
                cycles.append((start, end))

    logger.debug(
        f"Segmented {len(cycles)} valid gait cycles from {len(gait_phase)} samples"
    )
    return cycles


def resample_to_percent(
    signal: np.ndarray,
    n_points: int = 101,
) -> np.ndarray:
    """Resample a variable-length signal to fixed percentage points.

    Parameters
    ----------
    signal : ndarray, shape (L,)
        Signal for one gait cycle.
    n_points : int
        Number of output points (101 for 0–100%).

    Returns
    -------
    ndarray, shape (n_points,)
        Resampled signal.
    """
    x_original = np.linspace(0, 100, len(signal))
    x_target = np.linspace(0, 100, n_points)
    f = interp1d(x_original, signal, kind="linear", fill_value="extrapolate")
    return f(x_target)


def compute_gait_cycle_averages(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    gait_phase: np.ndarray,
    min_cycle_samples: int = 100,
    max_cycle_samples: int = 400,
    n_points: int = 101,
) -> dict:
    """Compute gait-cycle-averaged curves and per-cycle metrics.

    Parameters
    ----------
    y_true : ndarray, shape (N,)
        Ground-truth moments.
    y_pred : ndarray, shape (N,)
        Predicted moments.
    gait_phase : ndarray, shape (N,)
        Heel-strike-segmented gait phase (column gp_hs_l).
    min_cycle_samples, max_cycle_samples : int
        Cycle length filters.
    n_points : int
        Number of points for resampled gait-cycle curves.

    Returns
    -------
    dict with keys:
        "percent_gait_cycle": ndarray (n_points,) — 0 to 100
        "true_mean": ndarray (n_points,)
        "true_std": ndarray (n_points,)
        "pred_mean": ndarray (n_points,)
        "pred_std": ndarray (n_points,)
        "per_cycle_rmse": list of float
        "n_cycles": int
    """
    cycles = segment_gait_cycles(
        gait_phase, min_cycle_samples, max_cycle_samples
    )

    if not cycles:
        logger.warning("No valid gait cycles found.")
        return {
            "percent_gait_cycle": np.linspace(0, 100, n_points),
            "true_mean": np.full(n_points, np.nan),
            "true_std": np.full(n_points, np.nan),
            "pred_mean": np.full(n_points, np.nan),
            "pred_std": np.full(n_points, np.nan),
            "per_cycle_rmse": [],
            "n_cycles": 0,
        }

    true_resampled = []
    pred_resampled = []
    per_cycle_rmse = []

    for start, end in cycles:
        true_cycle = y_true[start:end]
        pred_cycle = y_pred[start:end]

        # Per-cycle RMSE
        cycle_rmse = float(np.sqrt(np.mean((true_cycle - pred_cycle) ** 2)))
        per_cycle_rmse.append(cycle_rmse)

        # Resample to percentage
        true_resampled.append(resample_to_percent(true_cycle, n_points))
        pred_resampled.append(resample_to_percent(pred_cycle, n_points))

    true_arr = np.array(true_resampled)   # (n_cycles, n_points)
    pred_arr = np.array(pred_resampled)   # (n_cycles, n_points)

    return {
        "percent_gait_cycle": np.linspace(0, 100, n_points),
        "true_mean": np.mean(true_arr, axis=0),
        "true_std": np.std(true_arr, axis=0),
        "pred_mean": np.mean(pred_arr, axis=0),
        "pred_std": np.std(pred_arr, axis=0),
        "per_cycle_rmse": per_cycle_rmse,
        "n_cycles": len(cycles),
    }
