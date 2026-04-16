"""
src/evaluation/statistics.py
Statistical analysis: Bland-Altman limits of agreement, hypothesis tests,
and effect size.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import stats as sp_stats


class BlandAltmanResult(NamedTuple):
    """Results from a Bland-Altman analysis."""
    mean_diff: float         # Mean bias
    std_diff: float          # SD of differences
    upper_loa: float         # Upper limit of agreement (+1.96 SD)
    lower_loa: float         # Lower limit of agreement (-1.96 SD)
    differences: np.ndarray  # All individual differences
    means: np.ndarray        # All individual means


def bland_altman(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> BlandAltmanResult:
    """Compute Bland-Altman limits of agreement.

    Parameters
    ----------
    y_true : ndarray, shape (N,)
        Ground-truth values.
    y_pred : ndarray, shape (N,)
        Predicted values.

    Returns
    -------
    BlandAltmanResult
    """
    differences = y_pred - y_true
    means = (y_true + y_pred) / 2.0
    mean_diff = float(np.mean(differences))
    std_diff = float(np.std(differences, ddof=1))

    return BlandAltmanResult(
        mean_diff=mean_diff,
        std_diff=std_diff,
        upper_loa=mean_diff + 1.96 * std_diff,
        lower_loa=mean_diff - 1.96 * std_diff,
        differences=differences,
        means=means,
    )


def paired_t_test(
    values_a: np.ndarray,
    values_b: np.ndarray,
) -> dict[str, float]:
    """Paired t-test for comparing two sets of per-subject metrics.

    Parameters
    ----------
    values_a, values_b : ndarray, shape (n_subjects,)
        Metric values from two conditions (e.g., two model variants).

    Returns
    -------
    dict with keys: t_statistic, p_value, cohens_d
    """
    t_stat, p_value = sp_stats.ttest_rel(values_a, values_b)
    d = cohens_d(values_a, values_b)

    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "cohens_d": d,
    }


def wilcoxon_test(
    values_a: np.ndarray,
    values_b: np.ndarray,
) -> dict[str, float]:
    """Wilcoxon signed-rank test (non-parametric alternative to paired t-test).

    Parameters
    ----------
    values_a, values_b : ndarray, shape (n_subjects,)

    Returns
    -------
    dict with keys: statistic, p_value
    """
    stat, p_value = sp_stats.wilcoxon(values_a, values_b)
    return {
        "statistic": float(stat),
        "p_value": float(p_value),
    }


def cohens_d(
    values_a: np.ndarray,
    values_b: np.ndarray,
) -> float:
    """Compute Cohen's d effect size for paired samples.

    Parameters
    ----------
    values_a, values_b : ndarray, shape (n_subjects,)

    Returns
    -------
    float
        Effect size (small ~0.2, medium ~0.5, large ~0.8).
    """
    diff = values_a - values_b
    d_mean = np.mean(diff)
    d_std = np.std(diff, ddof=1)
    if d_std < 1e-10:
        return 0.0
    return float(d_mean / d_std)
