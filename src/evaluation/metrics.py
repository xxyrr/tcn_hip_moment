"""
src/evaluation/metrics.py
Regression metrics for hip moment estimation evaluation.

All metrics operate on numpy arrays in physical units (Nm/kg).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats as sp_stats


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error.

    Parameters
    ----------
    y_true, y_pred : ndarray, shape (N,)

    Returns
    -------
    float
        RMSE in the same units as y (Nm/kg).
    """
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalized RMSE as percentage of the target range.

    Parameters
    ----------
    y_true, y_pred : ndarray, shape (N,)

    Returns
    -------
    float
        NRMSE in percent (0–100).
    """
    moment_range = np.ptp(y_true)  # max - min
    if moment_range < 1e-10:
        return float("inf")
    return float(rmse(y_true, y_pred) / moment_range * 100.0)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error.

    Parameters
    ----------
    y_true, y_pred : ndarray, shape (N,)

    Returns
    -------
    float
        MAE in Nm/kg.
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of Determination (R²).

    Parameters
    ----------
    y_true, y_pred : ndarray, shape (N,)

    Returns
    -------
    float
        R² (can be negative for very poor predictions).
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-10:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson Correlation Coefficient.

    Parameters
    ----------
    y_true, y_pred : ndarray, shape (N,)

    Returns
    -------
    float
        Pearson r in [-1, 1].
    """
    r, _ = sp_stats.pearsonr(y_true, y_pred)
    return float(r)


def compute_all_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute the full metric suite.

    Parameters
    ----------
    y_true, y_pred : ndarray, shape (N,)

    Returns
    -------
    dict
        Keys: rmse, nrmse, mae, r_squared, pearson_r.
    """
    return {
        "rmse": rmse(y_true, y_pred),
        "nrmse": nrmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r_squared": r_squared(y_true, y_pred),
        "pearson_r": pearson_r(y_true, y_pred),
    }


def aggregate_metrics(
    per_fold_metrics: list[dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Compute mean ± std across LOSO folds.

    Parameters
    ----------
    per_fold_metrics : list of dict
        One metric dictionary per fold.

    Returns
    -------
    dict
        For each metric key: {"mean": ..., "std": ...}.
    """
    if not per_fold_metrics:
        return {}

    keys = per_fold_metrics[0].keys()
    result = {}

    for key in keys:
        values = [m[key] for m in per_fold_metrics]
        result[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    return result


def format_metrics_table(
    per_fold_metrics: list[dict[str, float]],
    subjects: list[str],
) -> str:
    """Format per-fold metrics as a printable table.

    Parameters
    ----------
    per_fold_metrics : list of dict
        One metric dictionary per fold.
    subjects : list of str
        Subject codes corresponding to each fold.

    Returns
    -------
    str
        Formatted table string.
    """
    if not per_fold_metrics:
        return "No metrics to display."

    keys = list(per_fold_metrics[0].keys())
    header = f"{'Subject':<10}" + "".join(f"{k:>12}" for k in keys)
    separator = "-" * len(header)

    lines = [separator, header, separator]

    for subject, metrics in zip(subjects, per_fold_metrics):
        row = f"{subject:<10}" + "".join(
            f"{metrics[k]:>12.4f}" for k in keys
        )
        lines.append(row)

    lines.append(separator)

    # Aggregated row
    agg = aggregate_metrics(per_fold_metrics)
    mean_row = f"{'Mean':<10}" + "".join(
        f"{agg[k]['mean']:>12.4f}" for k in keys
    )
    std_row = f"{'± Std':<10}" + "".join(
        f"{agg[k]['std']:>12.4f}" for k in keys
    )
    lines.extend([mean_row, std_row, separator])

    return "\n".join(lines)
