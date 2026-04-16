"""
src/training/trainer.py
Training loop with early stopping, gradient clipping, and model checkpointing.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping monitor.

    Parameters
    ----------
    patience : int
        Number of epochs to wait for improvement before stopping.
    min_delta : float
        Minimum change to qualify as an improvement.
    """

    def __init__(self, patience: int = 20, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.best_epoch = 0

    def step(self, val_loss: float, epoch: int) -> bool:
        """Check whether training should stop.

        Parameters
        ----------
        val_loss : float
            Current validation loss.
        epoch : int
            Current epoch number.

        Returns
        -------
        bool
            True if training should stop.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


class Trainer:
    """Model trainer with full training loop.

    Parameters
    ----------
    model : nn.Module
        The TCN model.
    optimizer : Optimizer
        PyTorch optimizer.
    scheduler : _LRScheduler or similar
        Learning rate scheduler.
    criterion : nn.Module
        Loss function.
    device : torch.device
        Device to train on.
    gradient_clip_norm : float
        Maximum gradient norm for clipping.
    checkpoint_dir : str or Path
        Directory to save model checkpoints.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler,
        criterion: nn.Module,
        device: torch.device,
        gradient_clip_norm: float = 1.0,
        checkpoint_dir: str | Path = "./results/models",
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.device = device
        self.gradient_clip_norm = gradient_clip_norm
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train_one_epoch(self, dataloader: DataLoader) -> float:
        """Train for one epoch.

        Parameters
        ----------
        dataloader : DataLoader
            Training data loader.

        Returns
        -------
        float
            Mean training loss for this epoch.
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in dataloader:
            inputs = batch["input"].to(self.device)
            targets = batch["target"].to(self.device)

            self.optimizer.zero_grad()
            predictions = self.model(inputs)
            loss = self.criterion(predictions, targets)
            loss.backward()

            # Gradient clipping
            if self.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clip_norm
                )

            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> float:
        """Evaluate on validation or test data.

        Parameters
        ----------
        dataloader : DataLoader
            Validation/test data loader.

        Returns
        -------
        float
            Mean loss.
        """
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for batch in dataloader:
            inputs = batch["input"].to(self.device)
            targets = batch["target"].to(self.device)

            predictions = self.model(inputs)
            loss = self.criterion(predictions, targets)

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def predict(
        self, dataloader: DataLoader
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Generate predictions for an entire dataset.

        Parameters
        ----------
        dataloader : DataLoader
            Data loader (typically test set, with shuffle=False).

        Returns
        -------
        predictions : ndarray, shape (N,)
        targets : ndarray, shape (N,)
        gait_phases : ndarray or None, shape (N, n_gp_cols)
        """
        self.model.eval()
        all_preds, all_targets, all_gp = [], [], []

        for batch in dataloader:
            inputs = batch["input"].to(self.device)
            targets = batch["target"]

            preds = self.model(inputs).cpu()
            all_preds.append(preds.numpy())
            all_targets.append(targets.numpy())

            if "gait_phase" in batch:
                all_gp.append(batch["gait_phase"].numpy())

        predictions = np.concatenate(all_preds, axis=0).squeeze(-1)
        targets = np.concatenate(all_targets, axis=0).squeeze(-1)
        gait_phases = (
            np.concatenate(all_gp, axis=0) if all_gp else None
        )

        return predictions, targets, gait_phases

    def save_checkpoint(self, fold_idx: int, epoch: int, val_loss: float) -> Path:
        """Save a model checkpoint.

        Parameters
        ----------
        fold_idx : int
            Current LOSO fold index.
        epoch : int
            Current epoch.
        val_loss : float
            Validation loss at this checkpoint.

        Returns
        -------
        Path
            Path to the saved checkpoint.
        """
        path = self.checkpoint_dir / f"model_fold{fold_idx:02d}.pt"
        torch.save(
            {
                "fold_idx": fold_idx,
                "epoch": epoch,
                "val_loss": val_loss,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )
        return path

    def load_checkpoint(self, path: str | Path) -> dict:
        """Load a model checkpoint.

        Parameters
        ----------
        path : path-like
            Path to the checkpoint file.

        Returns
        -------
        dict
            Checkpoint dictionary.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        return checkpoint

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        max_epochs: int,
        fold_idx: int = 0,
        early_stopping: EarlyStopping | None = None,
        logger_callback=None,
    ) -> dict:
        """Full training loop.

        Parameters
        ----------
        train_loader : DataLoader
            Training data.
        val_loader : DataLoader
            Validation data.
        max_epochs : int
            Maximum number of epochs.
        fold_idx : int
            Current fold index (for checkpointing).
        early_stopping : EarlyStopping, optional
            Early stopping monitor.
        logger_callback : callable, optional
            Function called with (epoch, metrics_dict) each epoch.

        Returns
        -------
        dict with keys: best_epoch, best_val_loss, train_history, val_history
        """
        train_history = []
        val_history = []
        best_val_loss = float("inf")
        best_epoch = 0

        pbar = tqdm(range(max_epochs), desc=f"Fold {fold_idx:02d}")

        for epoch in pbar:
            t0 = time.time()

            train_loss = self.train_one_epoch(train_loader)
            val_loss = self.evaluate(val_loader)

            # Learning rate scheduling
            if hasattr(self.scheduler, "step"):
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0

            train_history.append(train_loss)
            val_history.append(val_loss)

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                self.save_checkpoint(fold_idx, epoch, val_loss)

            pbar.set_postfix(
                train=f"{train_loss:.6f}",
                val=f"{val_loss:.6f}",
                best=f"{best_val_loss:.6f}",
                lr=f"{current_lr:.2e}",
            )

            if logger_callback:
                logger_callback(
                    epoch,
                    {
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "learning_rate": current_lr,
                        "epoch_time_s": elapsed,
                    },
                )

            # Early stopping check
            if early_stopping and early_stopping.step(val_loss, epoch):
                logger.info(
                    f"Early stopping at epoch {epoch}. "
                    f"Best epoch: {best_epoch}, best val loss: {best_val_loss:.6f}"
                )
                break

        # Restore best model
        best_path = self.checkpoint_dir / f"model_fold{fold_idx:02d}.pt"
        if best_path.exists():
            self.load_checkpoint(best_path)
            logger.info(f"Restored best model from epoch {best_epoch}")

        return {
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "train_history": train_history,
            "val_history": val_history,
        }
