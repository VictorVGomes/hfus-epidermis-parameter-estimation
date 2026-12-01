"""Generic Segmentation Model using TIMM encoders."""

import segmentation_models_pytorch as smp
import timm
from torch import Tensor
import torch.nn as nn

from src.models.architectures.factory import REG

# Mapping of segmentation architectures that support custom encoders
SMP_ARCHITECTURES = {
    "Unet": smp.Unet,
    "UnetPlusPlus": smp.UnetPlusPlus,
    "MAnet": smp.MAnet,
    "LinkNet": smp.Linknet,
    "FPN": smp.FPN,
    "PSPNet": smp.PSPNet,
    "PAN": smp.PAN,
    "DeepLabV3": smp.DeepLabV3,
    "DeepLabV3Plus": smp.DeepLabV3Plus,
    "DPT": smp.DPT,
    "UPerNet": smp.UPerNet,
    "Segformer": smp.Segformer,
}


@REG
class TimmModel(nn.Module):
    """Generic segmentation model using TIMM encoders.

    This class uses timm (pytorch-image-models) pretrained backbones
    as encoders for segmentation_models_pytorch architectures.
    """

    def __init__(
        self,
        architecture: str = "Unet",
        in_channels: int = 3,
        n_classes: int = 1,
        encoder_name: str = "resnet34",
        encoder_weights: str = "imagenet",
        **kwargs,
    ) -> None:
        """Initialize the TIMM-based segmentation model.

        Args:
            architecture: Segmentation architecture from smp.
            in_channels: Number of input image channels.
            n_classes: Number of output segmentation classes.
            encoder_name: TIMM model name for the encoder backbone.
            encoder_weights: Pretrained weights for the encoder.
            **kwargs: Additional model-specific parameters.
        """
        super().__init__()
        self.architecture = architecture
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.encoder_name = encoder_name
        self.encoder_weights = encoder_weights
        self.kwargs = kwargs

        # Validate architecture
        if architecture not in SMP_ARCHITECTURES:
            raise ValueError(
                f"Architecture {architecture} not supported. "
                f"Available architectures: {list(SMP_ARCHITECTURES.keys())}"
            )

        # Validate that the encoder exists in timm
        if encoder_name not in timm.list_models(pretrained=True):
            # Check if it exists without pretrained requirement
            available = timm.list_models(pretrained=False)
            if encoder_name not in available:
                raise ValueError(
                    f"Encoder {encoder_name} not found in timm. "
                    f"Use timm.list_models() to see available models."
                )

        # Get the smp architecture class
        smp_class = SMP_ARCHITECTURES[architecture]

        # Create timm encoder
        encoder = timm.create_model(
            encoder_name,
            pretrained=True if encoder_weights == "imagenet" else False,
            features_only=True,
            in_chans=in_channels,
        )

        # Get encoder out channels
        encoder.feature_info.channels()  # type: ignore[union-attr, operator]

        # Instantiate the smp model with custom encoder
        self.model = smp_class(
            encoder=encoder,
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=n_classes,
            **kwargs,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the model.

        Args:
            x: Input tensor of shape (batch, channels, height, width).

        Returns:
            Logits tensor of shape (batch, n_classes, height, width).
        """
        return self.model(x)
