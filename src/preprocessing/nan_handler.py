"""
src/preprocessing/nan_handler.py
NaN detection, row dropping, and contiguous segment extraction.

After merging and filtering, NaN rows are dropped and the remaining data
is segmented into contiguous blocks. Sliding windows are only created
within each contiguous segment to avoid spanning temporal gaps.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ContiguousSegment(NamedTuple):
    """A contiguous block of valid data within a trial."""
    start_idx: int   # Inclusive index in the original (post-drop) array
    end_idx: int     # Exclusive index
    length: int


def drop_nan_rows(
    exo: pd.DataFrame,
    moment: pd.Series,
    gait_phase: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame | None, np.ndarray]:
    """Drop rows where any sensor or label value is NaN.

    Parameters
    ----------
    exo : DataFrame
        Sensor data, shape (T, n_channels).
    moment : Series
        Ground-truth moment, shape (T,).
    gait_phase : DataFrame, optional
        Gait phase data (NaN here does NOT cause row dropping).

    Returns
    -------
    exo_clean, moment_clean, gp_clean, valid_mask
        Cleaned arrays and the boolean mask of valid rows.
    """
    valid_mask = ~(exo.isna().any(axis=1) | moment.isna())
    n_total = len(valid_mask)
    n_valid = valid_mask.sum()
    n_dropped = n_total - n_valid

    if n_dropped > 0:
        logger.debug(
            f"Dropped {n_dropped}/{n_total} NaN rows "
            f"({n_dropped / n_total * 100:.1f}%)"
        )

    exo_clean = exo[valid_mask].reset_index(drop=True)
    moment_clean = moment[valid_mask].reset_index(drop=True)
    gp_clean = (
        gait_phase[valid_mask].reset_index(drop=True)
        if gait_phase is not None
        else None
    )

    return exo_clean, moment_clean, gp_clean, valid_mask.values


def find_contiguous_segments(
    valid_mask: np.ndarray,
    min_length: int = 186,
) -> list[ContiguousSegment]:
    """Identify contiguous blocks of True values in a boolean mask.

    After NaN rows are dropped, the *original* row indices may have gaps.
    This function finds runs of consecutive True values in the mask to
    identify temporal segments that are safe for windowing.

    Parameters
    ----------
    valid_mask : ndarray of bool, shape (T,)
        True where the row is valid (non-NaN), False otherwise.
    min_length : int
        Minimum segment length to keep (must be >= window size).

    Returns
    -------
    list of ContiguousSegment
        Segments meeting the minimum length requirement.
    """
    if len(valid_mask) == 0:
        return []

    segments = []
    in_segment = False
    start = 0

    for i, is_valid in enumerate(valid_mask):
        if is_valid and not in_segment:
            start = i
            in_segment = True
        elif not is_valid and in_segment:
            length = i - start
            if length >= min_length:
                segments.append(ContiguousSegment(start, i, length))
            in_segment = False

    # Handle segment running to the end
    if in_segment:
        length = len(valid_mask) - start
        if length >= min_length:
            segments.append(ContiguousSegment(start, len(valid_mask), length))

    logger.debug(
        f"Found {len(segments)} contiguous segments "
        f"(min_length={min_length}) from {len(valid_mask)} rows"
    )
    return segments


def segment_trial_data(
    exo: pd.DataFrame,
    moment: pd.Series,
    gait_phase: pd.DataFrame | None,
    min_segment_length: int = 186,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    """Drop NaN rows and split a trial into contiguous data segments.

    This is the main entry point combining NaN dropping and segmentation.

    Parameters
    ----------
    exo : DataFrame, shape (T, n_channels)
        Raw or filtered sensor data.
    moment : Series, shape (T,)
        Ground-truth moments.
    gait_phase : DataFrame or None, shape (T, n_gp_cols)
        Gait phase data.
    min_segment_length : int
        Minimum contiguous segment length to retain.

    Returns
    -------
    list of (exo_seg, moment_seg, gp_seg) tuples
        Each element is a numpy array for one contiguous segment.
        exo_seg: shape (L, n_channels), moment_seg: shape (L,),
        gp_seg: shape (L, n_gp_cols) or None.
    """
    # First, find contiguous valid regions in the ORIGINAL data
    valid_mask = ~(exo.isna().any(axis=1) | moment.isna()).values
    segments_info = find_contiguous_segments(valid_mask, min_segment_length)

    result = []
    for seg in segments_info:
        exo_seg = exo.iloc[seg.start_idx:seg.end_idx].values.astype(np.float64)
        moment_seg = moment.iloc[seg.start_idx:seg.end_idx].values.astype(np.float64)

        if gait_phase is not None:
            gp_seg = gait_phase.iloc[seg.start_idx:seg.end_idx].values.astype(
                np.float64
            )
        else:
            gp_seg = None

        result.append((exo_seg, moment_seg, gp_seg))

    return result
