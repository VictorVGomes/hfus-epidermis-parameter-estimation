from torch import Tensor, cat
import torch.nn as nn
from torch.nn.functional import pad

from src.models.base import ConnectedModel, RegularModel


class Conv(RegularModel):
    """2D convolutional layer wrapping nn.Conv2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        bias: bool = True,
        padding: int = 0,
    ) -> None:
        """Initialize Conv layer.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            kernel_size: Size of convolutional kernel.
            bias: Whether to include bias term.
            padding: Padding added to input.
        """
        super().__init__()
        self.layer = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
        )


class ConvLayer(RegularModel):
    """Convolutional block: Conv -> BatchNorm -> ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        groupnorm: bool = False,
        groupnorm_groups: int = 8,
    ) -> None:
        """Initialize ConvLayer.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            kernel_size: Size of convolutional kernel.
            groupnorm: Whether to use group normalization.
            groupnorm_groups: Number of groups in group normalization.
        """
        norm = (
            nn.BatchNorm2d(out_channels)
            if not groupnorm
            else nn.GroupNorm(
                num_groups=groupnorm_groups, num_channels=out_channels
            )
        )
        super().__init__()
        self.layer = nn.Sequential(
            Conv(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                bias=False,
                padding=1,
            ),
            norm,
            nn.ReLU(),
        )


class DoubleConv(RegularModel):
    """Two consecutive convolutional blocks."""

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        groupnorm: bool = False,
        groupnorm_groups: int = 8,
    ) -> None:
        """Initialize DoubleConv.

        Args:
            in_channels: Number of input channels.
            mid_channels: Number of intermediate channels.
            out_channels: Number of output channels.
            kernel_size: Size of convolutional kernel.
            groupnorm: Whether to use group normalization.
            groupnorm_groups: Number of groups in group normalization.
        """
        super().__init__()
        self.layer = nn.Sequential(
            ConvLayer(
                in_channels=in_channels,
                out_channels=mid_channels,
                kernel_size=kernel_size,
                groupnorm=groupnorm,
                groupnorm_groups=groupnorm_groups,
            ),
            ConvLayer(
                in_channels=mid_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                groupnorm=groupnorm,
                groupnorm_groups=groupnorm_groups,
            ),
        )


class DoubleDownConv(RegularModel):
    """Downsampling block: MaxPool -> DoubleConv."""

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        groupnorm: bool = False,
        groupnorm_groups: int = 8,
    ) -> None:
        """Initialize DoubleDownConv.

        Args:
            in_channels: Number of input channels.
            mid_channels: Number of intermediate channels.
            out_channels: Number of output channels.
            kernel_size: Size of convolutional kernel.
            groupnorm: Whether to use group normalization.
            groupnorm_groups: Number of groups in group normalization.
        """
        super().__init__()
        self.layer = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(
                in_channels=in_channels,
                mid_channels=mid_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                groupnorm=groupnorm,
                groupnorm_groups=groupnorm_groups,
            ),
        )


class DoubleUpConv(ConnectedModel):
    """Upsampling block with skip connection concatenation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = True,
        groupnorm: bool = False,
        groupnorm_groups: int = 8,
    ) -> None:
        """Initialize DoubleUpConv.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            bilinear: Whether to use bilinear upsampling.
            groupnorm: Whether to use group normalization.
            groupnorm_groups: Number of groups in group normalization.
        """
        super().__init__()
        mid_channels = in_channels // 2
        self.up: nn.Module
        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode="bilinear", align_corners=True
            )
            self.conv = DoubleConv(
                in_channels,
                mid_channels,
                out_channels,
                groupnorm=groupnorm,
                groupnorm_groups=groupnorm_groups,
            )
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, mid_channels, kernel_size=2, stride=2
            )
            self.conv = DoubleConv(
                in_channels,
                mid_channels,
                out_channels,
                groupnorm=groupnorm,
                groupnorm_groups=groupnorm_groups,
            )

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        """Upsample and concatenate with skip connection.

        Args:
            x1: Input tensor from deeper layer.
            x2: Skip connection tensor.

        Returns:
            Combined feature tensor.
        """
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = pad(
            x1,
            [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2],
        )
        x = cat((x1, x2), dim=1)
        return self.conv(x)  # type: ignore[no-any-return]
