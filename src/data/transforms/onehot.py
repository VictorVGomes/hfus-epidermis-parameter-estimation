"""One-Hot Encoding transform for label images.

This module provides one-hot encoding functionality for converting label images
where each pixel has the same value across all 3 channels (e.g., [3, 3, 3])
into one-hot encoded format (e.g., [0, 0, 1]).

Example:
    Using one-hot encoding in dataset configuration:

        transforms = [
            {"name": "one_hot_encode", "init_args": {"class_mapping": {1: 0, 2: 1, 3: 2}}, "call_args": {}}
        ]

Author:
    UNICAMP
"""

from collections.abc import Mapping
from typing import Any

from torch import Tensor, zeros_like


class OneHotEncoder:
    """One-hot encodes a label image.

    Converts a label image where each pixel has the same value across all
    three channels (e.g., pixel value 3 in RGB means [3, 3, 3]) into a
    one-hot encoded format where only the channel corresponding to the
    class index contains 1, and all other channels are 0.

    Example:
        If class_mapping={1: 0, 2: 1, 3: 2} and a pixel has value 3:
            Input:  [3, 3, 3]  (same value in all channels)
            Output: [0, 0, 1]  (one-hot encoded, channel 2 = 1)

        If class_mapping={10: 0, 20: 1, 30: 2} and a pixel has value 20:
            Input:  [20, 20, 20]
            Output: [0, 1, 0]  (one-hot encoded, channel 1 = 1)
    """

    def __init__(
        self,
        class_mapping: dict[int, int] | None = None,
        num_classes: int | None = None,
    ) -> None:
        """
        Initialize the one-hot encoder.

        Args:
            class_mapping: Dictionary mapping original pixel values to channel indices.
                          Keys are the original pixel values from the image.
                          Values are the channel indices in the one-hot output.
                          Example: {1: 0, 2: 1, 3: 2} means:
                              - Original value 1 → channel 0
                              - Original value 2 → channel 1
                              - Original value 3 → channel 2
                          If None, uses default 1-indexed mapping (1→0, 2→1, etc.)
            num_classes: Number of output channels. If class_mapping is provided,
                        this is inferred from max(channel_index) + 1.
                        Required if class_mapping is None.
        """
        if class_mapping is None:
            if num_classes is None:
                raise ValueError(
                    "Either `class_mapping` or `num_classes` must be provided."
                )
            if num_classes < 1:
                raise ValueError(
                    f"`num_classes` must be at least 1, got {num_classes}"
                )
            # Default 1-indexed mapping: {1: 0, 2: 1, ..., num_classes: num_classes-1}
            self.class_mapping = {i + 1: i for i in range(num_classes)}
            self.num_classes = num_classes
        else:
            if not isinstance(class_mapping, Mapping):
                raise TypeError(
                    f"`class_mapping` must be a dict, got {type(class_mapping)}"
                )
            if len(class_mapping) == 0:
                raise ValueError("`class_mapping` cannot be empty.")
            # Validate mapping values are non-negative integers
            for original_value, channel_index in class_mapping.items():
                if not isinstance(channel_index, int) or channel_index < 0:
                    raise ValueError(
                        f"Channel indices must be non-negative integers. "
                        f"Got {original_value} -> {channel_index}"
                    )
            self.class_mapping = dict(class_mapping)
            # Infer num_classes from max channel index + 1
            self.num_classes = max(class_mapping.values()) + 1

        # Create reverse mapping: original_value -> channel_index
        self._reverse_mapping = self.class_mapping

    def __call__(
        self,
        image: Tensor,
        is_target: bool = False,
        **_: Any,
    ) -> Tensor:
        """
        One-hot encode the input label image.

        Args:
            image: Input tensor of shape [C, H, W] where C=3 (RGB).
            is_target: Must be True for this transform.

        Returns:
            One-hot encoded tensor of shape [num_classes, H, W].
            Each pixel has a 1 in the channel corresponding to its class.
        """
        if not is_target:
            return image
        class_values = image[0, :, :].long()

        # Validate all class values are in the mapping
        unique_values = class_values.unique()
        for val in unique_values:
            val_int = val.item()
            if val_int not in self._reverse_mapping:
                available = sorted(self._reverse_mapping.keys())
                raise ValueError(
                    f"Found pixel value {val_int} not in class_mapping. "
                    f"Available values: {available}"
                )

        # Create one-hot encoding: [num_classes, H, W]
        one_hot = Tensor().new_zeros(
            (self.num_classes, image.shape[1], image.shape[2]),
            dtype=image.dtype if image.dtype.is_floating_point else None,
        )

        # Apply mapping to get channel indices
        class_indices = zeros_like(class_values)
        for original_value, channel_index in self._reverse_mapping.items():
            mask = class_values == original_value
            class_indices[mask] = channel_index

        # Scatter to create one-hot encoding
        if image.is_floating_point():
            one_hot.scatter_(0, class_indices.unsqueeze(0), 1.0)
        else:
            one_hot.scatter_(0, class_indices.unsqueeze(0), 1)

        return one_hot

    def __repr__(self) -> str:
        """Return string representation of the encoder."""
        mapping_str = str(self.class_mapping)
        if len(mapping_str) > 50:
            mapping_str = mapping_str[:47] + "..."
        return f"OneHotEncoder(class_mapping={mapping_str})"
