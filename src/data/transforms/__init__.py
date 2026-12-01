"""Data Transforms module.

This module provides image transformation utilities for preprocessing
data in the skin ultrasound measurements estimation pipeline.

Available Transforms:
    - resize: Image resizing functionality via ImageResizer

Example:
    Using transforms in dataset configuration:

        from src.data.transforms import resize

        transforms = [
            {"name": "one_hot_encode", "init_args": {"num_classes": 3}, "call_args": {}},
            {"name": "resize", "init_args": {}, "call_args": {"width": 512, "height": 512}},
        ]

Author:
    UNICAMP
"""

from src.data.transforms.onehot import (
    OneHotEncoder as one_hot_encode,  # noqa: F401
)
from src.data.transforms.resizer import ImageResizer as resize  # noqa: F401
from src.data.transforms.single_channel_encoder import (
    SingleChannelEncoder as single_channel_encoder,  # noqa: F401
)
