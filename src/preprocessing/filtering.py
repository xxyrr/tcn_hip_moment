"""
src/preprocessing/filtering.py
Butterworth low-pass filtering for raw IMU sensor channels.

Signals already filtered in the dataset (enc_angle_l, enc_velo_l, moments)
are skipped. Only raw IMU channels (thigh accel/gyro, pelvis accel/gyro)
receive additional filtering.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

logger = logging.getLogger(__name__)

# Minimum number of samples for stable filtfilt operation.
# Rule of thumb: 3 * max(len(a), len(b)) where a,b are filter coefficients.
MIN_SAMPLES_FOR_FILTER = 30


def design_butterworth(
    cutoff_hz: float,
    fs_hz: float,
    order: int = 4,
    btype: str = "low",
) -> tuple[np.ndarray, np.ndarray]:
    """Design a Butterworth filter and return (b, a) coefficients.

    Parameters
    ----------
    cutoff_hz : float
        Cutoff frequency in Hz.
    fs_hz : float
        Sampling frequency in Hz.
    order : int
        Filter order.
    btype : str
        Filter type ('low', 'high', 'band').

    Returns
    -------
    b, a : ndarray
        Numerator and denominator polynomial coefficients.
    """
    nyquist = fs_hz / 2.0
    normalized_cutoff = cutoff_hz / nyquist

    if normalized_cutoff >= 1.0:
        raise ValueError(
            f"Cutoff frequency ({cutoff_hz} Hz) must be less than "
            f"Nyquist frequency ({nyquist} Hz)."
        )

    b, a = butter(order, normalized_cutoff, btype=btype)
    return b, a


def apply_lowpass_filter(
    signal: np.ndarray,
    cutoff_hz: float,
    fs_hz: float,
    order: int = 4,
    zero_phase: bool = True,
) -> np.ndarray:
    """Apply a low-pass Butterworth filter to a 1-D signal.

    Parameters
    ----------
    signal : ndarray, shape (T,)
        Input signal.
    cutoff_hz : float
        Cutoff frequency in Hz.
    fs_hz : float
        Sampling rate in Hz.
    order : int
        Filter order.
    zero_phase : bool
        If True, use ``filtfilt`` for zero-phase filtering (non-causal).

    Returns
    -------
    ndarray, shape (T,)
        Filtered signal.
    """
    if len(signal) < MIN_SAMPLES_FOR_FILTER:
        logger.warning(
            f"Signal too short ({len(signal)} samples) for stable filtering. "
            f"Returning unfiltered signal."
        )
        return signal.copy()

    b, a = design_butterworth(cutoff_hz, fs_hz, order, btype="low")

    if zero_phase:
        # padlen must be < signal length; default is 3*max(len(a),len(b))
        padlen = min(3 * max(len(a), len(b)), len(signal) - 1)
        return filtfilt(b, a, signal, padlen=padlen)
    else:
        from scipy.signal import lfilter
        return lfilter(b, a, signal)


def filter_imu_columns(
    df: pd.DataFrame,
    skip_columns: list[str],
    cutoff_hz: float = 25.0,
    fs_hz: float = 200.0,
    order: int = 4,
    zero_phase: bool = True,
) -> pd.DataFrame:
    """Apply low-pass filter to all columns except those in skip_columns.

    This function filters the raw IMU channels while leaving pre-filtered
    signals (encoder position/velocity) untouched.

    Parameters
    ----------
    df : DataFrame
        Sensor data with shape (T, n_channels).
    skip_columns : list of str
        Column names to skip (already filtered in dataset).
    cutoff_hz : float
        Low-pass cutoff frequency in Hz.
    fs_hz : float
        Sampling rate in Hz.
    order : int
        Butterworth filter order.
    zero_phase : bool
        If True, use zero-phase filtering.

    Returns
    -------
    DataFrame
        Copy of input with filtered IMU columns.
    """
    result = df.copy()

    for col in result.columns:
        if col in skip_columns:
            continue

        values = result[col].values.astype(np.float64)

        # Skip columns that are entirely NaN
        if np.all(np.isnan(values)):
            continue

        # For columns with scattered NaN: interpolate, filter, then re-mask
        nan_mask = np.isnan(values)
        if nan_mask.any():
            # Linear interpolation over NaN gaps for filtering stability
            valid_idx = np.where(~nan_mask)[0]
            if len(valid_idx) < MIN_SAMPLES_FOR_FILTER:
                continue
            values_interp = np.interp(
                np.arange(len(values)), valid_idx, values[valid_idx]
            )
            values_filtered = apply_lowpass_filter(
                values_interp, cutoff_hz, fs_hz, order, zero_phase
            )
            # Re-apply original NaN mask
            values_filtered[nan_mask] = np.nan
            result[col] = values_filtered
        else:
            result[col] = apply_lowpass_filter(
                values, cutoff_hz, fs_hz, order, zero_phase
            )

    return result
