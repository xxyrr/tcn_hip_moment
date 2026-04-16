"""
src/utils/logging_utils.py
Training logger that writes to CSV files and optionally to TensorBoard.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

SummaryWriter = None  # Lazy-loaded from torch.utils.tensorboard when needed


class TrainingLogger:
    """Dual CSV + TensorBoard logger for training metrics.

    Parameters
    ----------
    log_dir : str or Path
        Directory to write TensorBoard event files.
    csv_path : str or Path
        Path to the CSV log file.
    use_tensorboard : bool
        Whether to also log to TensorBoard.
    """

    def __init__(
        self,
        log_dir: str | Path,
        csv_path: str | Path,
        use_tensorboard: bool = True,
    ):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

        self._csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer: csv.DictWriter | None = None
        self._fieldnames: list[str] | None = None

        self.tb_writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter as _SW
                Path(log_dir).mkdir(parents=True, exist_ok=True)
                self.tb_writer = _SW(log_dir=str(log_dir))
            except ImportError:
                pass  # TensorBoard not available

    def log(self, step: int, metrics: dict[str, Any]) -> None:
        """Log a dictionary of metrics at the given step.

        Parameters
        ----------
        step : int
            Current epoch or global step.
        metrics : dict
            Key-value pairs of metric names and their values.
        """
        row = {"step": step, **metrics}

        # Lazily initialize CSV header on first log call
        if self._csv_writer is None:
            self._fieldnames = list(row.keys())
            self._csv_writer = csv.DictWriter(
                self._csv_file, fieldnames=self._fieldnames
            )
            self._csv_writer.writeheader()

        self._csv_writer.writerow(row)
        self._csv_file.flush()

        if self.tb_writer is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.tb_writer.add_scalar(key, value, step)

    def close(self) -> None:
        """Flush and close all writers."""
        self._csv_file.close()
        if self.tb_writer is not None:
            self.tb_writer.close()
