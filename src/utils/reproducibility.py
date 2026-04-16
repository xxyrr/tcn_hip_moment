"""
src/utils/reproducibility.py
Seed setting and deterministic configuration for full reproducibility.

Call ``set_seed(42)`` at the top of every script before any computation.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set all random seeds and configure deterministic execution.

    Parameters
    ----------
    seed : int
        Global random seed.
    deterministic : bool
        If True, enforce deterministic cuDNN algorithms (may reduce speed).
    """
    import torch  # Lazy import to avoid import-time dependency

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # PyTorch >= 1.8 environment variable for full determinism
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        try:
            torch.use_deterministic_algorithms(True)
        except AttributeError:
            pass  # Older PyTorch versions

    print(f"[Reproducibility] Seed={seed}, Deterministic={deterministic}")
