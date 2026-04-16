"""
scripts/_preprocess_helpers.py
Shared helpers for loading preprocessed data in training and evaluation scripts.
(Avoids importing from 01_preprocess.py directly.)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def load_subject_segments(
    processed_dir: Path,
    subject: str,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray | None]]:
    """Load preprocessed segments for one subject from .npz file.

    Parameters
    ----------
    processed_dir : Path
        Path to data/processed/ directory.
    subject : str
        Subject code (e.g., "AB15").

    Returns
    -------
    exo_segments : list of ndarray, each shape (L_i, 14)
    moment_segments : list of ndarray, each shape (L_i,)
    gp_segments : list of ndarray or None, each shape (L_i, 2)
    """
    path = processed_dir / subject / "segments.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Preprocessed data not found at {path}. "
            f"Run 'python scripts/01_preprocess.py' first."
        )

    data = np.load(path, allow_pickle=False)
    n_segments = int(data["n_segments"][0])

    exo_segments = [data[f"exo_{i}"] for i in range(n_segments)]
    moment_segments = [data[f"moment_{i}"] for i in range(n_segments)]
    gp_segments = []
    for i in range(n_segments):
        key = f"gp_{i}"
        gp_segments.append(data[key] if key in data else None)

    return exo_segments, moment_segments, gp_segments
