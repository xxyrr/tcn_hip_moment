"""
src/training/loso.py
Leave-One-Subject-Out (LOSO) cross-validation orchestrator.

Manages the 20-fold LOSO loop: for each fold, one subject is held out as
the test set, two subjects are randomly selected for validation, and the
remaining 17 subjects form the training set.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import NamedTuple

logger = logging.getLogger(__name__)


class FoldSplit(NamedTuple):
    """Subject assignment for one LOSO fold."""
    fold_idx: int
    test_subject: str
    val_subjects: list[str]
    train_subjects: list[str]


def generate_loso_splits(
    subjects: list[str],
    n_val_subjects: int = 2,
    seed: int = 42,
) -> list[FoldSplit]:
    """Generate LOSO fold definitions.

    Parameters
    ----------
    subjects : list of str
        All subject codes (e.g., ["AB15", ..., "AB34"]).
    n_val_subjects : int
        Number of subjects to hold out for validation per fold.
    seed : int
        Base random seed. Each fold uses ``seed + fold_idx``.

    Returns
    -------
    list of FoldSplit
        One entry per fold (one per subject).
    """
    subjects = sorted(subjects)
    splits = []

    for fold_idx, test_subject in enumerate(subjects):
        remaining = [s for s in subjects if s != test_subject]

        # Deterministic random selection of validation subjects
        rng = random.Random(seed + fold_idx)
        val_subjects = sorted(rng.sample(remaining, min(n_val_subjects, len(remaining))))
        train_subjects = sorted([s for s in remaining if s not in val_subjects])

        split = FoldSplit(
            fold_idx=fold_idx,
            test_subject=test_subject,
            val_subjects=val_subjects,
            train_subjects=train_subjects,
        )
        splits.append(split)

        logger.debug(
            f"Fold {fold_idx:02d}: test={test_subject}, "
            f"val={val_subjects}, train={len(train_subjects)} subjects"
        )

    logger.info(
        f"Generated {len(splits)} LOSO folds for {len(subjects)} subjects "
        f"(val={n_val_subjects} per fold)"
    )
    return splits


@dataclass
class FoldResult:
    """Container for results from one LOSO fold."""
    fold_idx: int
    test_subject: str
    best_epoch: int
    best_val_loss: float
    train_history: list[float] = field(default_factory=list)
    val_history: list[float] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
