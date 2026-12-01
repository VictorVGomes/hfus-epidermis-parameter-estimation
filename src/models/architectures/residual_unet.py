"""Residual U-Net segmentation architecture.

Replaces each double-conv block with a residual block (He et al., 2016),
adding identity shortcuts around each encoder/decoder stage. Residual
connections improve gradient flow, alleviate vanishing gradients, and
often speed up convergence—especially useful when training from scratch
on small medical imaging datasets.

Author:
    Victor Vinicius Gomes (UNICAMP)
"""

import torch
from torch import Tensor
import torch.nn as nn
from torch.nn.functional import pad

from src.models.architectures.factory import REG
from src.models.convolutional import Conv


class ResidualBlock(nn.Module):
    """Two-layer residual block with pre-activation (BN → ReLU → Conv).

    Uses a 1×1 projection shortcut when input and output channels differ.
    GroupNorm is supported as a drop-in replacement for BatchNorm.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        groupnorm: Use GroupNorm instead of BatchNorm.
        groupnorm_groups: Number of groups for GroupNorm.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        groupnorm: bool = False,
        groupnorm_groups: int = 8,
    ) -> None:
        super().__init__()

        def _norm(channels: int) -> nn.Module:
            if groupnorm:
                return nn.GroupNorm(min(groupnorm_groups, channels), channels)
            return nn.BatchNorm2d(channels)

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, padding=1, bias=False
        )
        self.bn1 = _norm(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, padding=1, bias=False
        )
        self.bn2 = _norm(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                _norm(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class ResidualDownBlock(nn.Module):
    """Downsampling stage: MaxPool2d → ResidualBlock.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        groupnorm: Use GroupNorm.
        groupnorm_groups: Groups for GroupNorm.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        groupnorm: bool = False,
        groupnorm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.layer = nn.Sequential(
            nn.MaxPool2d(2),
            ResidualBlock(
                in_channels, out_channels, groupnorm, groupnorm_groups
            ),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layer(x)


class ResidualUpBlock(nn.Module):
    """Upsampling stage with skip connection and residual convolution.

    Args:
        in_channels: Total channels after skip concatenation.
        out_channels: Output channels.
        bilinear: Use bilinear upsampling; False uses ConvTranspose2d.
        groupnorm: Use GroupNorm.
        groupnorm_groups: Groups for GroupNorm.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = True,
        groupnorm: bool = False,
        groupnorm_groups: int = 8,
    ) -> None:
        super().__init__()
        mid_channels = in_channels // 2

        self.up: nn.Module
        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode="bilinear", align_corners=True
            )
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, mid_channels, kernel_size=2, stride=2
            )

        self.conv = ResidualBlock(
            in_channels, out_channels, groupnorm, groupnorm_groups
        )

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        """Upsample x1, concatenate with x2, apply residual conv.

        Args:
            x1: Decoder feature map.
            x2: Encoder skip connection.

        Returns:
            Merged feature map.
        """
        x1 = self.up(x1)
        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)
        x1 = pad(
            x1,
            [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2],
        )
        x = torch.cat([x1, x2], dim=1)
        return self.conv(x)


@REG
class ResidualUNet(nn.Module):
    """U-Net with residual blocks at every encoder/decoder stage.

    Residual shortcuts allow gradients to flow freely during backprop,
    which is especially helpful when training from scratch on limited
    data. The architecture follows the same spatial layout as UNet but
    each double-conv stage is replaced by a ResidualBlock.

    Args:
        in_channels: Number of input image channels.
        n_classes: Number of output segmentation classes.
        bilinear: Use bilinear upsampling in decoder.
        groupnorm: Use GroupNorm instead of BatchNorm.
        weight_init_params: Keyword arguments forwarded to init_weights().

    Example:
        >>> model = ResidualUNet(in_channels=3, n_classes=3)
        >>> logits = model(torch.rand(2, 3, 256, 256))  # (2, 3, 256, 256)
    """

    def __init__(
        self,
        in_channels: int,
        n_classes: int,
        bilinear: bool = False,
        groupnorm: bool = False,
        weight_init_params: dict | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        bilinear_factor = 2 if bilinear else 1

        # Encoder
        self.channel_expansion = ResidualBlock(in_channels, 64, groupnorm, 16)
        self.down1 = ResidualDownBlock(64, 128, groupnorm, 32)
        self.down2 = ResidualDownBlock(128, 256, groupnorm, 64)
        self.down3 = ResidualDownBlock(256, 512, groupnorm, 128)
        self.down4 = ResidualDownBlock(
            512,
            1024 // bilinear_factor,
            groupnorm,
            min(32, (1024 // bilinear_factor) // 4),
        )

        # Decoder
        self.up1 = ResidualUpBlock(
            1024,
            512 // bilinear_factor,
            bilinear,
            groupnorm,
            min(32, (512 // bilinear_factor) // 4),
        )
        self.up2 = ResidualUpBlock(
            512,
            256 // bilinear_factor,
            bilinear,
            groupnorm,
            min(32, (256 // bilinear_factor) // 4),
        )
        self.up3 = ResidualUpBlock(
            256,
            128 // bilinear_factor,
            bilinear,
            groupnorm,
            min(32, (128 // bilinear_factor) // 4),
        )
        self.up4 = ResidualUpBlock(128, 64, bilinear, groupnorm, 16)
        self.head = Conv(64, n_classes, padding=1)

        weight_init_params = (
            weight_init_params if weight_init_params is not None else {}
        )
        self.init_weights(**weight_init_params)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through Residual U-Net.

        Args:
            x: Input tensor of shape (B, in_channels, H, W).

        Returns:
            Logits of shape (B, n_classes, H, W).
        """
        x1 = self.channel_expansion(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.head(x)

    def init_weights(
        self,
        init_type: str = "kaiming_normal",
        nonlinearity: str = "relu",
    ) -> None:
        """Initialize model weights.

        Args:
            init_type: One of 'kaiming_normal', 'kaiming_uniform',
                'xavier_normal', 'xavier_uniform', 'orthogonal'.
            nonlinearity: Nonlinearity type for Kaiming init.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if init_type == "kaiming_normal":
                    nn.init.kaiming_normal_(
                        m.weight, mode="fan_out", nonlinearity=nonlinearity
                    )
                elif init_type == "kaiming_uniform":
                    nn.init.kaiming_uniform_(
                        m.weight, mode="fan_out", nonlinearity=nonlinearity
                    )
                elif init_type == "xavier_normal":
                    nn.init.xavier_normal_(m.weight)
                elif init_type == "xavier_uniform":
                    nn.init.xavier_uniform_(m.weight)
                elif init_type == "orthogonal":
                    nn.init.orthogonal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
