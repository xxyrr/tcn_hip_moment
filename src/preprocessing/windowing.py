"""
src/preprocessing/windowing.py
Sliding window construction within contiguous data segments.

Windows are created only within contiguous segments to avoid spanning
temporal gaps caused by NaN removal. Each window produces one (X, y, gp)
triplet where X is the sensor history and y is the moment at the last
timestep.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def create_windows_from_segment(
    exo_seg: np.ndarray,
    moment_seg: np.ndarray,
    gp_seg: np.ndarray | None,
    window_size: int = 186,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Create sliding windows from a single contiguous segment.

    Parameters
    ----------
    exo_seg : ndarray, shape (L, n_channels)
        Sensor data for one contiguous segment.
    moment_seg : ndarray, shape (L,)
        Ground-truth moment for the same segment.
    gp_seg : ndarray or None, shape (L, n_gp_cols)
        Gait phase data (used for evaluation, not as model input).
    window_size : int
        Number of timesteps per window (186 for 930 ms at 200 Hz).
    stride : int
        Step between consecutive windows (1 for maximum overlap).

    Returns
    -------
    X : ndarray, shape (N, n_channels, window_size)
        Input windows in PyTorch convention (channels first).
    y : ndarray, shape (N,)
        Target moments at the last timestep of each window.
    gp : ndarray or None, shape (N, n_gp_cols)
        Gait phase at the last timestep of each window.
    """
    L = len(exo_seg)

    if L < window_size:
        logger.debug(
            f"Segment too short ({L} < {window_size}), skipping."
        )
        return np.empty((0,)), np.empty((0,)), None

    # Number of windows
    n_windows = (L - window_size) // stride + 1

    n_channels = exo_seg.shape[1]
    X = np.empty((n_windows, n_channels, window_size), dtype=np.float32)
    y = np.empty((n_windows,), dtype=np.float32)

    if gp_seg is not None:
        n_gp_cols = gp_seg.shape[1]
        gp = np.empty((n_windows, n_gp_cols), dtype=np.float32)
    else:
        gp = None

    for i in range(n_windows):
        start = i * stride
        end = start + window_size

        # (window_size, n_channels) → (n_channels, window_size) for PyTorch
        X[i] = exo_seg[start:end].T
        y[i] = moment_seg[end - 1]  # Label at the last timestep

        if gp is not None:
            gp[i] = gp_seg[end - 1]

    return X, y, gp


def create_windows_from_segments(
    segments: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    window_size: int = 186,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Create sliding windows from multiple contiguous segments.

    Parameters
    ----------
    segments : list of (exo_seg, moment_seg, gp_seg) tuples
        Output from ``nan_handler.segment_trial_data`` or similar.
    window_size : int
        Samples per window.
    stride : int
        Stride between windows.

    Returns
    -------
    X : ndarray, shape (N_total, n_channels, window_size)
    y : ndarray, shape (N_total,)
    gp : ndarray or None, shape (N_total, n_gp_cols)
    """
    all_X, all_y, all_gp = [], [], []

    for exo_seg, moment_seg, gp_seg in segments:
        X, y, gp = create_windows_from_segment(
            exo_seg, moment_seg, gp_seg, window_size, stride
        )
        if len(X) == 0:
            continue
        all_X.append(X)
        all_y.append(y)
        if gp is not None:
            all_gp.append(gp)

    if not all_X:
        logger.warning("No windows created from any segment.")
        return np.empty((0,)), np.empty((0,)), None

    X_out = np.concatenate(all_X, axis=0)
    y_out = np.concatenate(all_y, axis=0)
    gp_out = np.concatenate(all_gp, axis=0) if all_gp else None

    logger.info(
        f"Created {X_out.shape[0]} windows "
        f"(shape: {X_out.shape}) from {len(segments)} segments"
    )

    return X_out, y_out, gp_out
