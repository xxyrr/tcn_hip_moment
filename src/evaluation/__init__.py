# src/evaluation/__init__.py
"""Evaluation: metrics, gait cycle analysis, statistics, and visualization."""

from .metrics import (
    rmse,
    nrmse,
    mae,
    r_squared,
    pearson_r,
    compute_all_metrics,
    aggregate_metrics,
    format_metrics_table,
)
from .gait_cycle import (
    segment_gait_cycles,
    compute_gait_cycle_averages,
)
from .statistics import (
    bland_altman,
    paired_t_test,
    wilcoxon_test,
    cohens_d,
)
from .visualization import (
    plot_time_series,
    plot_scatter,
    plot_bland_altman,
    plot_error_distribution,
    plot_gait_cycle_average,
    plot_training_curves,
    plot_subject_performance,
)

__all__ = [
    "rmse", "nrmse", "mae", "r_squared", "pearson_r",
    "compute_all_metrics", "aggregate_metrics", "format_metrics_table",
    "segment_gait_cycles", "compute_gait_cycle_averages",
    "bland_altman", "paired_t_test", "wilcoxon_test", "cohens_d",
    "plot_time_series", "plot_scatter", "plot_bland_altman",
    "plot_error_distribution", "plot_gait_cycle_average",
    "plot_training_curves", "plot_subject_performance",
]
