"""Resize a pytorch image using the requested technique."""

from torch import Tensor
import torch.nn.functional as F

from src.data.transforms.base import BaseTransform


class ImageResizer(BaseTransform):
    """Resizes a PyTorch image using the requested technique."""

    def __init__(self, method: str = "bilinear"):
        """
        Initialize the resizer.

        Args:
            method: Interpolation method ('bilinear', 'nearest', 'bicubic')
        """
        super().__init__()
        self.method = method

    def __call__(
        self,
        image: Tensor,
        width: int,
        height: int,
        is_label: bool = False,
        **_,
    ) -> Tensor:
        """
        Resize image to specified dimensions.

        Args:
            image: Input tensor of shape [C, H, W]
            width: Target width (W')
            height: Target height (H')
            is_label: Overrides self.method if the image is a label (y).

        Returns:
            Resized tensor of shape [C, H', W']
        """
        image = image.unsqueeze(0)
        mode = "nearest" if is_label else self.method

        # Resize using interpolate
        resized = F.interpolate(
            image.float(),
            size=(height, width),
            mode=mode,
            align_corners=False if mode != "nearest" else None,
        )
        return resized.squeeze(0)

    def __repr__(self):
        return f"""Image resizer initialized with method={self.method}."""
