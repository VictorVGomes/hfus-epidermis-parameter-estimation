"""Single Channel Encoding transform for label images.

This module provides single channel encoding functionality for converting label images
where each pixel has the same value across all 3 channels (e.g., [3, 3, 3])
into a single channel encoding format, where a single channel is created, mapping the pixel values to a single class.

Example:
    Using single channel encoding in dataset configuration:

        transforms = [
            {"name": "single_channel_encoder", "init_args": {"class_mapping": {1: 0, 2: 1, 3: 2}}, "call_args": {}}
        ]

Author:
    UNICAMP
"""

from torch import Tensor

from src.data.transforms.base import BaseTransform


class SingleChannelEncoder(BaseTransform):
    def __init__(self, class_mapping: dict):
        self.mapping = class_mapping

    def __call__(self, image: Tensor, is_target: bool = False, **_) -> Tensor:
        """Apply single channel enconding.

        Args:
            image (Tensor): Input image of shape [C, H, W].
            is_target (bool): Whether input is target. If it is not, function is not applied.
                Defaults to `False`.

        Returns:
            (Tensor): Encoded image.
        """
        if is_target:
            image = image[0, ...].long().unsqueeze(0)  # shape=[1, H, W]
            unique_values = set(image.unique().tolist())
            diff = unique_values - set(self.mapping.keys())
            if len(diff) != 0:
                raise ValueError(f"Values {diff} not found in mapping.")
            image.apply_(lambda value: self.mapping[value])
        return image

    def __repr__(self):
        return f"Single channel encoder initialized with parameters: `class_mapping`={self.mapping}."
