# src/training/__init__.py
"""Training loop, early stopping, and LOSO cross-validation."""

from .loso import generate_loso_splits, FoldSplit, FoldResult

# Trainer and EarlyStopping require torch — import directly where needed:
#   from src.training.trainer import Trainer, EarlyStopping

__all__ = [
    "Trainer",
    "EarlyStopping",
    "generate_loso_splits",
    "FoldSplit",
    "FoldResult",
]
