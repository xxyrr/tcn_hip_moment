"""
src/preprocessing/dataset.py
PyTorch Dataset and DataLoader factory for windowed exoskeleton data.

Design notes:
  - Data is stored as numpy arrays and converted to tensors on-the-fly in
    __getitem__ to avoid the massive shared-memory allocation that causes
    "Couldn't open shared file mapping" errors on Windows.
  - On Windows, num_workers is forced to 0 because multiprocessing with
    large tensor datasets is unreliable (spawn-based process start +
    shared memory limits).
"""

from __future__ import annotations

import platform
import logging

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)

_IS_WINDOWS = platform.system() == "Windows"


class HipMomentDataset(Dataset):
    """PyTorch Dataset for windowed hip moment estimation.

    Data is kept as numpy arrays internally and converted to tensors
    per-sample in __getitem__. This avoids allocating a single huge
    tensor that must be shared across worker processes.

    Parameters
    ----------
    X : ndarray, shape (N, n_channels, window_size)
        Input sensor windows (float32).
    y : ndarray, shape (N,)
        Target hip moments in Nm/kg (float32).
    gait_phase : ndarray or None, shape (N, n_gp_cols)
        Gait phase data for evaluation. Not used during training.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        gait_phase: np.ndarray | None = None,
    ):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.y = np.ascontiguousarray(y, dtype=np.float32)
        self.gait_phase = (
            np.ascontiguousarray(gait_phase, dtype=np.float32)
            if gait_phase is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Return a single sample as a dictionary of tensors.

        Returns
        -------
        dict with keys:
            "input": Tensor, shape (n_channels, window_size)
            "target": Tensor, shape (1,)
            "gait_phase": Tensor, shape (n_gp_cols,) — only if available
        """
        sample = {
            "input": torch.from_numpy(self.X[idx].copy()),
            "target": torch.tensor([self.y[idx]], dtype=torch.float32),
        }
        if self.gait_phase is not None:
            sample["gait_phase"] = torch.from_numpy(self.gait_phase[idx].copy())
        return sample


def create_dataloader(
    dataset: HipMomentDataset,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> DataLoader:
    """Create a DataLoader from a HipMomentDataset.

    On Windows, ``num_workers`` is automatically set to 0 because
    multi-process data loading with large datasets triggers shared-memory
    errors (error code 1450: insufficient system resources).

    Parameters
    ----------
    dataset : HipMomentDataset
        The dataset to wrap.
    batch_size : int
        Batch size.
    shuffle : bool
        Whether to shuffle the data each epoch.
    num_workers : int
        Number of parallel data loading workers.
    pin_memory : bool
        Pin memory for faster GPU transfer.
    drop_last : bool
        Drop the last incomplete batch if True.

    Returns
    -------
    DataLoader
    """
    if _IS_WINDOWS and num_workers > 0:
        logger.info(
            f"Windows detected: setting num_workers=0 (was {num_workers}) "
            f"to avoid shared-memory errors with large datasets."
        )
        num_workers = 0

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
    )
