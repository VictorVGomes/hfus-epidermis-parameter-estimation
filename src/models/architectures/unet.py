from torch import Tensor
import torch.nn as nn

from src.models.architectures.factory import REG
from src.models.convolutional import (
    Conv,
    DoubleConv,
    DoubleDownConv,
    DoubleUpConv,
)


@REG
class UNet(nn.Module):
    """U-Net encoder-decoder architecture for segmentation."""

    def __init__(
        self,
        in_channels: int,
        n_classes: int,
        bilinear: bool = False,
        groupnorm: bool = False,
        weight_init_params: dict | None = None,
    ) -> None:
        """Initialize U-Net.

        Args:
            in_channels: Number of input image channels.
            n_classes: Number of output segmentation classes.
            bilinear: Whether to use bilinear upsampling.
            groupnorm: Whether to use Group Normalization.
            weight_init_params: weight_init_params.
        """
        super().__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        bilinear_rescaling_factor = 2 if bilinear else 1
        self.channel_expansion = DoubleConv(
            in_channels, 32, 64, 3, groupnorm, 16
        )
        self.down1 = DoubleDownConv(64, 64, 128, 3, groupnorm, 32)
        self.down2 = DoubleDownConv(128, 128, 256, 3, groupnorm, 64)
        self.down3 = DoubleDownConv(256, 256, 512, 3, groupnorm, 128)
        self.down4 = DoubleDownConv(
            512,
            512,
            1024 // bilinear_rescaling_factor,
            3,
            groupnorm,
            min(32, (1024 // bilinear_rescaling_factor) // 4),
        )
        self.up1 = DoubleUpConv(
            1024,
            512 // bilinear_rescaling_factor,
            bilinear,
            groupnorm,
            min(32, (512 // bilinear_rescaling_factor) // 4),
        )
        self.up2 = DoubleUpConv(
            512,
            256 // bilinear_rescaling_factor,
            bilinear,
            groupnorm,
            min(32, (256 // bilinear_rescaling_factor) // 4),
        )
        self.up3 = DoubleUpConv(
            256,
            128 // bilinear_rescaling_factor,
            bilinear,
            groupnorm,
            min(32, (128 // bilinear_rescaling_factor) // 4),
        )
        self.up4 = DoubleUpConv(128, 64, bilinear, groupnorm, 16)
        self.head = Conv(64, n_classes, padding=1)
        weight_init_params = (
            weight_init_params if weight_init_params is not None else {}
        )
        self.init_weights(**weight_init_params)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through U-Net.

        Args:
            x: Input tensor of shape (batch, channels, height, width).

        Returns:
            Logits tensor of shape (batch, n_classes, height, width).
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
        logits = self.head(x)
        return logits

    def init_weights(
        self,
        init_type: str = "kaiming_normal",
        nonlinearity: str = "relu",
    ) -> None:
        """Initialize model weights.

        Args:
            init_type: Initialization method ('kaiming_normal', 'kaiming_uniform',
                    'xavier_normal', 'xavier_uniform', 'orthogonal').
            nonlinearity: Nonlinearity type for Kaiming init ('relu', 'leaky_relu', etc.).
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
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
