"""Base neural network modules for U-Net architecture."""

from abc import abstractmethod

from torch import Tensor
import torch.nn as nn


class RegularModel(nn.Module):
    """Base class for regular models with sequential layers.

    Attributes:
        layer: Sequential container for model layers.
    """

    layer: nn.Module

    def __init__(self) -> None:
        """Initialize the RegularModel."""
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the model.

        Args:
            x: Input tensor of shape (batch, channels, height, width).

        Returns:
            Output tensor of same spatial dimensions.
        """
        return self.layer(x)


class ConnectedModel(nn.Module):
    """Base class for connected models with two input tensors.

    Attributes:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        bilinear: Whether to use bilinear upsampling.
    """

    in_channels: int
    out_channels: int
    bilinear: bool = True

    def __init__(self) -> None:
        """Initialize the ConnectedModel."""
        super().__init__()

    @abstractmethod
    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        """Forward pass combining two input tensors.

        Args:
            x1: First input tensor from encoder path.
            x2: Second input tensor from skip connection.

        Returns:
            Combined output tensor.
        """
