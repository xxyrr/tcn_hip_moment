"""
src/model/tcn.py
Temporal Convolutional Network for hip moment estimation.

Architecture (from Molinaro et al.):
    Input (14 ch, 186 timesteps)
      → 5 Residual Blocks (dilation = 1, 2, 4, 8, 16)
      → Extract features at final timestep
      → Fully Connected (50 → 1)
      → Output: hip moment in Nm/kg

Each Residual Block:
    Conv1D → WeightNorm → ReLU → Dropout →
    Conv1D → WeightNorm → ReLU → Dropout
    + residual skip connection (1×1 Conv if channel mismatch)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


class CausalConv1d(nn.Module):
    """1D causal convolution with left-only zero padding.

    Ensures the output at time t depends only on inputs at time ≤ t.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Convolution kernel size.
    dilation : int
        Dilation factor.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
            padding=0,  # We handle padding manually
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor, shape (batch, channels, time)

        Returns
        -------
        Tensor, shape (batch, out_channels, time)
        """
        # Left-pad with zeros for causal convolution
        x = F.pad(x, (self.padding, 0))
        return self.conv(x)


class ResidualBlock(nn.Module):
    """TCN Residual Block (1D Conv Block).

    Contains two causal convolution layers, each followed by weight
    normalization, ReLU activation, and spatial dropout. A residual
    skip connection adds the block input to the output (with a 1×1
    convolution if channel dimensions differ).

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Convolution kernel size.
    dilation : int
        Dilation factor for this block.
    dropout : float
        Dropout probability for spatial dropout.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        # First convolutional sub-layer
        self.conv1 = weight_norm(
            CausalConv1d(in_channels, out_channels, kernel_size, dilation).conv
        )
        self.pad1 = (kernel_size - 1) * dilation

        # Second convolutional sub-layer
        self.conv2 = weight_norm(
            CausalConv1d(out_channels, out_channels, kernel_size, dilation).conv
        )
        self.pad2 = (kernel_size - 1) * dilation

        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

        # Residual connection (1×1 conv if channel dimensions differ)
        self.residual_conv = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize convolution weights with Kaiming normal."""
        for module in [self.conv1, self.conv2]:
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor, shape (batch, in_channels, time)

        Returns
        -------
        Tensor, shape (batch, out_channels, time)
        """
        residual = self.residual_conv(x)

        # Sub-layer 1: causal conv → weight norm (built-in) → ReLU → dropout
        out = F.pad(x, (self.pad1, 0))
        out = self.conv1(out)
        out = self.relu(out)
        out = self.dropout(out)

        # Sub-layer 2: causal conv → weight norm (built-in) → ReLU → dropout
        out = F.pad(out, (self.pad2, 0))
        out = self.conv2(out)
        out = self.relu(out)
        out = self.dropout(out)

        # Residual addition
        return out + residual


class TCN(nn.Module):
    """Temporal Convolutional Network backbone.

    Stacks multiple residual blocks with exponentially increasing dilation
    factors to create an exponentially large receptive field.

    Parameters
    ----------
    n_inputs : int
        Number of input channels (14 for the exoskeleton sensor suite).
    n_channels : int
        Number of channels in each residual block.
    kernel_size : int
        Convolution kernel size.
    dilations : list of int
        Dilation factor for each residual block.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        n_inputs: int,
        n_channels: int,
        kernel_size: int,
        dilations: list[int],
        dropout: float = 0.1,
    ):
        super().__init__()

        layers = []
        for i, dilation in enumerate(dilations):
            in_ch = n_inputs if i == 0 else n_channels
            layers.append(
                ResidualBlock(
                    in_channels=in_ch,
                    out_channels=n_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )

        self.network = nn.Sequential(*layers)
        self.receptive_field = self._compute_receptive_field(
            kernel_size, dilations
        )

    @staticmethod
    def _compute_receptive_field(
        kernel_size: int, dilations: list[int]
    ) -> int:
        """Compute the effective receptive field in samples."""
        # Each block has 2 conv layers; each adds (kernel_size - 1) * dilation
        return 1 + 2 * (kernel_size - 1) * sum(dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through all residual blocks.

        Parameters
        ----------
        x : Tensor, shape (batch, n_inputs, time)

        Returns
        -------
        Tensor, shape (batch, n_channels, time)
        """
        return self.network(x)


class HipMomentTCN(nn.Module):
    """Complete model: TCN backbone + fully connected output layer.

    Parameters
    ----------
    n_inputs : int
        Number of input sensor channels.
    n_channels : int
        Hidden channel size for TCN blocks.
    kernel_size : int
        Convolution kernel size.
    dilations : list of int
        Dilation factors for each residual block.
    dropout : float
        Dropout probability.
    output_size : int
        Number of output values (1 for single-joint moment).
    """

    def __init__(
        self,
        n_inputs: int = 14,
        n_channels: int = 50,
        kernel_size: int = 4,
        dilations: list[int] | None = None,
        dropout: float = 0.1,
        output_size: int = 1,
    ):
        super().__init__()

        if dilations is None:
            dilations = [1, 2, 4, 8, 16]

        self.tcn = TCN(
            n_inputs=n_inputs,
            n_channels=n_channels,
            kernel_size=kernel_size,
            dilations=dilations,
            dropout=dropout,
        )

        # Fully connected output: features at last timestep → moment estimate
        self.fc = nn.Linear(n_channels, output_size)

        self._n_inputs = n_inputs
        self._n_channels = n_channels
        self._kernel_size = kernel_size
        self._dilations = dilations

    @property
    def receptive_field(self) -> int:
        """Effective receptive field in samples."""
        return self.tcn.receptive_field

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor, shape (batch, n_inputs, time)
            Windowed sensor data.

        Returns
        -------
        Tensor, shape (batch, output_size)
            Predicted hip moment(s).
        """
        # TCN backbone: (batch, n_inputs, time) → (batch, n_channels, time)
        features = self.tcn(x)

        # Extract features at the last timestep
        last_features = features[:, :, -1]  # (batch, n_channels)

        # Fully connected output (linear activation for regression)
        return self.fc(last_features)  # (batch, output_size)

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def summary(self) -> str:
        """Return a human-readable model summary string."""
        lines = [
            "=" * 60,
            "HipMomentTCN Summary",
            "=" * 60,
            f"  Input channels:    {self._n_inputs}",
            f"  Hidden channels:   {self._n_channels}",
            f"  Kernel size:       {self._kernel_size}",
            f"  Dilations:         {self._dilations}",
            f"  Residual blocks:   {len(self._dilations)}",
            f"  Receptive field:   {self.receptive_field} samples "
            f"({self.receptive_field / 200 * 1000:.0f} ms at 200 Hz)",
            f"  Trainable params:  {self.count_parameters():,}",
            "=" * 60,
        ]
        return "\n".join(lines)
