"""
src/preprocessing/data_loader.py
Load and merge exo.csv, moment.csv, and gp.csv for each trial.

The dataset directory structure is:
    data/raw/{SubjectCode}/{TrialName}/exo.csv
    data/raw/{SubjectCode}/{TrialName}/moment.csv
    data/raw/{SubjectCode}/{TrialName}/gp.csv

This module discovers all level-ground (LG) trials for specified subjects
and merges the three CSV files on the shared ``time`` column.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import pandas as pd

logger = logging.getLogger(__name__)


class TrialData(NamedTuple):
    """Container for one merged trial."""
    subject: str
    trial_name: str
    exo: pd.DataFrame        # Sensor columns only (14 input channels)
    moment: pd.Series         # hip_moment_l
    gait_phase: pd.DataFrame  # gp_hs_l, gp_to_l
    time: pd.Series           # Original time column for reference


def discover_trials(
    data_root: str | Path,
    subjects: list[str],
    mode_filter: str = "LG",
) -> list[tuple[str, Path]]:
    """Find all trial directories matching the mode filter.

    Parameters
    ----------
    data_root : path-like
        Root directory containing subject folders.
    subjects : list of str
        Subject codes to include (e.g., ["AB15", ..., "AB34"]).
    mode_filter : str
        Ambulation mode prefix to filter on (default "LG").

    Returns
    -------
    list of (subject_code, trial_path) tuples
    """
    data_root = Path(data_root)
    trials = []

    for subject in sorted(subjects):
        subject_dir = data_root / subject
        if not subject_dir.is_dir():
            logger.warning(f"Subject directory not found: {subject_dir}")
            continue

        for trial_dir in sorted(subject_dir.iterdir()):
            if trial_dir.is_dir() and trial_dir.name.startswith(f"{mode_filter}_"):
                trials.append((subject, trial_dir))

    logger.info(
        f"Discovered {len(trials)} {mode_filter} trials across "
        f"{len(subjects)} subjects"
    )
    return trials


def load_trial(
    subject: str,
    trial_path: Path,
    input_columns: list[str],
    label_column: str,
    gait_phase_columns: list[str] | None = None,
) -> TrialData | None:
    """Load and merge a single trial's CSV files.

    The three CSV files (exo.csv, moment.csv, gp.csv) are merged on the
    ``time`` column using an inner join so only timesteps present in all
    files are retained.

    Parameters
    ----------
    subject : str
        Subject code (e.g., "AB15").
    trial_path : Path
        Path to the trial directory.
    input_columns : list of str
        Column names to extract from exo.csv.
    label_column : str
        Column name for the ground-truth moment in moment.csv.
    gait_phase_columns : list of str, optional
        Columns to extract from gp.csv. Defaults to ["gp_hs_l", "gp_to_l"].

    Returns
    -------
    TrialData or None
        Merged trial data, or None if required files are missing.
    """
    if gait_phase_columns is None:
        gait_phase_columns = ["gp_hs_l", "gp_to_l"]

    exo_path = trial_path / "exo.csv"
    moment_path = trial_path / "moment.csv"
    gp_path = trial_path / "gp.csv"

    # Check required files exist
    if not exo_path.exists() or not moment_path.exists():
        logger.warning(
            f"Missing exo.csv or moment.csv for {subject}/{trial_path.name}, "
            f"skipping trial."
        )
        return None

    try:
        exo_df = pd.read_csv(exo_path)
        moment_df = pd.read_csv(moment_path)
    except Exception as e:
        logger.warning(f"Error reading CSVs for {subject}/{trial_path.name}: {e}")
        return None

    # Validate required columns exist
    missing_exo = [c for c in input_columns if c not in exo_df.columns]
    if missing_exo:
        logger.warning(
            f"Missing input columns {missing_exo} in "
            f"{subject}/{trial_path.name}/exo.csv, skipping."
        )
        return None

    if label_column not in moment_df.columns:
        logger.warning(
            f"Missing label column '{label_column}' in "
            f"{subject}/{trial_path.name}/moment.csv, skipping."
        )
        return None

    # Merge exo and moment on time
    merged = pd.merge(
        exo_df[["time"] + input_columns],
        moment_df[["time", label_column]],
        on="time",
        how="inner",
    )

    # Merge gait phase if available
    if gp_path.exists():
        try:
            gp_df = pd.read_csv(gp_path)
            available_gp_cols = [c for c in gait_phase_columns if c in gp_df.columns]
            if available_gp_cols:
                merged = pd.merge(
                    merged,
                    gp_df[["time"] + available_gp_cols],
                    on="time",
                    how="left",
                )
        except Exception as e:
            logger.warning(f"Could not load gp.csv for {subject}/{trial_path.name}: {e}")

    # Ensure gait phase columns exist (fill with NaN if missing)
    for col in gait_phase_columns:
        if col not in merged.columns:
            merged[col] = float("nan")

    if len(merged) == 0:
        logger.warning(f"Empty merge for {subject}/{trial_path.name}, skipping.")
        return None

    return TrialData(
        subject=subject,
        trial_name=trial_path.name,
        exo=merged[input_columns],
        moment=merged[label_column],
        gait_phase=merged[gait_phase_columns],
        time=merged["time"],
    )


def load_subject_data(
    data_root: str | Path,
    subject: str,
    input_columns: list[str],
    label_column: str,
    mode_filter: str = "LG",
    gait_phase_columns: list[str] | None = None,
) -> list[TrialData]:
    """Load all matching trials for a single subject.

    Parameters
    ----------
    data_root : path-like
        Root data directory.
    subject : str
        Subject code.
    input_columns : list of str
        Input feature column names.
    label_column : str
        Label column name.
    mode_filter : str
        Ambulation mode filter.
    gait_phase_columns : list of str, optional
        Gait phase column names.

    Returns
    -------
    list of TrialData
        Successfully loaded trials for this subject.
    """
    trials = discover_trials(data_root, [subject], mode_filter)
    loaded = []

    for subj, trial_path in trials:
        trial = load_trial(
            subj, trial_path, input_columns, label_column, gait_phase_columns
        )
        if trial is not None:
            loaded.append(trial)

    logger.info(f"Loaded {len(loaded)} trials for subject {subject}")
    return loaded
