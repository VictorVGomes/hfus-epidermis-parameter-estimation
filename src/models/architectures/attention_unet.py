"""Attention U-Net segmentation architecture.

Implements the attention gate mechanism from:
    Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas", MIDL 2018.

Attention gates suppress activations in irrelevant background regions and
highlight salient features useful for the segmentation task. Particularly
effective for medical image segmentation with small ROIs.

Author:
    Victor Vinicius Gomes (UNICAMP)
"""

import torch
from torch import Tensor
import torch.nn as nn
from torch.nn.functional import pad

from src.models.architectures.factory import REG
from src.models.convolutional import Conv, DoubleConv, DoubleDownConv


class AttentionGate(nn.Module):
    """Soft attention gate for skip connection refinement.

    Computes a spatial attention map from the gating signal (decoder) and
    the skip connection (encoder) to focus on relevant regions.

    Args:
        g_channels: Channels in the gating signal (from decoder).
        x_channels: Channels in the skip connection (from encoder).
    """

    def __init__(self, g_channels: int, x_channels: int) -> None:
        super().__init__()
        inter_channels = max(x_channels // 2, 1)
        self.W_g = nn.Conv2d(
            g_channels, inter_channels, kernel_size=1, bias=False
        )
        self.W_x = nn.Conv2d(
            x_channels, inter_channels, kernel_size=1, bias=False
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: Tensor, x: Tensor) -> Tensor:
        """Compute attended skip connection.

        Args:
            g: Gating signal from decoder of shape (B, g_channels, H, W).
            x: Skip connection from encoder of shape (B, x_channels, H, W).

        Returns:
            Attended skip connection of same shape as x.
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class AttentionDoubleUpConv(nn.Module):
    """Upsampling block with attention gate on the skip connection.

    Mirrors DoubleUpConv but applies an attention gate to the skip
    connection before concatenation, filtering out irrelevant features.

    Args:
        in_channels: Total channels after concatenation (decoder + skip).
        out_channels: Output channels after convolution.
        bilinear: Use bilinear upsampling; False uses ConvTranspose2d.
        groupnorm: Use GroupNorm instead of BatchNorm.
        groupnorm_groups: Number of groups for GroupNorm.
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

        # After upsampling both decoder and skip have mid_channels
        self.attention = AttentionGate(
            g_channels=mid_channels, x_channels=mid_channels
        )
        self.conv = DoubleConv(
            in_channels,
            mid_channels,
            out_channels,
            groupnorm=groupnorm,
            groupnorm_groups=groupnorm_groups,
        )

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        """Upsample, attend skip connection, concatenate, convolve.

        Args:
            x1: Decoder feature map (deeper level).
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
        x2 = self.attention(x1, x2)
        x = torch.cat([x1, x2], dim=1)
        return self.conv(x)


@REG
class AttentionUNet(nn.Module):
    """Attention U-Net encoder-decoder architecture.

    Extends the standard U-Net with soft attention gates on all skip
    connections, allowing the network to focus on task-relevant regions
    and suppress irrelevant background features.

    The encoder and bottleneck are identical to UNet; only the decoder
    uses attention-gated skip connections.

    Args:
        in_channels: Number of input image channels.
        n_classes: Number of output segmentation classes.
        bilinear: Use bilinear upsampling in decoder (halves parameter count).
        groupnorm: Use GroupNorm instead of BatchNorm.
        weight_init_params: Keyword arguments forwarded to init_weights().

    Example:
        >>> model = AttentionUNet(in_channels=3, n_classes=3)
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

        # Encoder (identical to UNet)
        self.channel_expansion = DoubleConv(
            in_channels, 32, 64, 3, groupnorm, 16
        )
        self.down1 = DoubleDownConv(64, 64, 128, 3, groupnorm, 32)
        self.down2 = DoubleDownConv(128, 128, 256, 3, groupnorm, 64)
        self.down3 = DoubleDownConv(256, 256, 512, 3, groupnorm, 128)
        self.down4 = DoubleDownConv(
            512,
            512,
            1024 // bilinear_factor,
            3,
            groupnorm,
            min(32, (1024 // bilinear_factor) // 4),
        )

        # Attention decoder
        self.up1 = AttentionDoubleUpConv(
            1024,
            512 // bilinear_factor,
            bilinear,
            groupnorm,
            min(32, (512 // bilinear_factor) // 4),
        )
        self.up2 = AttentionDoubleUpConv(
            512,
            256 // bilinear_factor,
            bilinear,
            groupnorm,
            min(32, (256 // bilinear_factor) // 4),
        )
        self.up3 = AttentionDoubleUpConv(
            256,
            128 // bilinear_factor,
            bilinear,
            groupnorm,
            min(32, (128 // bilinear_factor) // 4),
        )
        self.up4 = AttentionDoubleUpConv(128, 64, bilinear, groupnorm, 16)
        self.head = Conv(64, n_classes, padding=1)

        weight_init_params = (
            weight_init_params if weight_init_params is not None else {}
        )
        self.init_weights(**weight_init_params)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through Attention U-Net.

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
