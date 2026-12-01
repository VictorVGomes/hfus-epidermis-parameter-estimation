"""Generic Segmentation Model from segmentation_models_pytorch."""

import segmentation_models_pytorch as smp
from torch import Tensor
import torch.nn as nn

from src.models.architectures.factory import REG


@REG
class SegmentationModelPT(nn.Module):
    """Generic segmentation model wrapper for segmentation_models_pytorch.

    This class provides a unified interface for any segmentation model
    available in the segmentation_models_pytorch package.
    """

    def __init__(
        self,
        model_name: str = "Unet",
        in_channels: int = 3,
        n_classes: int = 1,
        encoder_name: str = "resnet34",
        encoder_weights: str = "imagenet",
        **kwargs,
    ) -> None:
        """Initialize the generic segmentation model.

        Args:
            model_name: Name of the segmentation model from smp.
            in_channels: Number of input image channels.
            n_classes: Number of output segmentation classes.
            encoder_name: Encoder name for the architecture.
            encoder_weights: Pretrained weights for the encoder.
            **kwargs: Additional model-specific parameters.
        """
        super().__init__()
        self.model_name = model_name
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.encoder_name = encoder_name
        self.encoder_weights = encoder_weights
        self.kwargs = kwargs

        # Normalize model name to match smp class attribute
        # Handle variations like "Unet", "UNet", "Unet++", "UnetPlusPlus"
        normalized_name = self._normalize_model_name(model_name)

        # Get the smp model class dynamically
        if not hasattr(smp, normalized_name):
            # Get all available classes from smp
            available = [
                x for x in dir(smp) if x[0].isupper() and not x.startswith("_")
            ]
            raise ValueError(
                f"Model {model_name} (normalized: {normalized_name}) not found in smp. "
                f"Available models: {available}"
            )

        smp_class = getattr(smp, normalized_name)

        # Instantiate the smp model
        self.model = smp_class(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=n_classes,
            **kwargs,
        )

    def _normalize_model_name(self, model_name: str) -> str:
        """Normalize model name to match smp class attribute names.

        Args:
            model_name: Raw model name from config.

        Returns:
            Normalized model name that matches smp class attribute.
        """
        # Handle common variations
        name_mappings = {
            "Unet": "Unet",
            "UNet": "Unet",
            "Unet++": "UnetPlusPlus",
            "UnetPlusPlus": "UnetPlusPlus",
            "MAnet": "MAnet",
            "LinkNet": "LinkNet",
            "Linknet": "LinkNet",  # Handle case variation
            "FPN": "FPN",
            "PSPNet": "PSPNet",
            "PAN": "PAN",
            "DeepLabV3": "DeepLabV3",
            "DeepLabV3Plus": "DeepLabV3Plus",
            "LCN": "LCN",
            "MigNet": "MigNet",
            "SMPModel": "SMPModel",
        }
        return name_mappings.get(model_name, model_name)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the model.

        Args:
            x: Input tensor of shape (batch, channels, height, width).

        Returns:
            Logits tensor of shape (batch, n_classes, height, width).
        """
        return self.model(x)
