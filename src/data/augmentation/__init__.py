"""Data Augmentation module.

This module provides image augmentation utilities applied at data loading time
(after caching). Unlike transforms which are applied during preprocessing/caching,
augmentations are applied dynamically when loading cached data.

Available Augmentations:
    - random_horizontal_flip: Random horizontal flip with probability p
    - random_vertical_flip: Random vertical flip with probability p
    - random_rotation: Random rotation within specified degrees
    - normalize: Normalize input images using mean and std
    - get_preprocessing_fn: Encoder-specific preprocessing using segmentation_models_pytorch

Example:
    Using augmentations in dataset configuration::

        augmentations:
          - name: random_horizontal_flip
            init_args: {p: 0.5}
          - name: random_rotation
            init_args: {degrees: 15}
          - name: get_preprocessing_fn
            init_args:
              encoder_name: resnet101
              encoder_weights: imagenet

Note:
    Augmentations are NOT part of the cache content. Changing augmentations
    will NOT trigger cache regeneration.

Author:
    UNICAMP
"""

from src.data.augmentation.geometric import (
    GetPreprocessingFn as get_preprocessing_fn,  # noqa: F401
)
from src.data.augmentation.geometric import (
    Normalize as normalize,  # noqa: F401
)
from src.data.augmentation.geometric import (
    RandomBrightness as random_brightness,  # noqa: F401
)
from src.data.augmentation.geometric import (
    RandomContrast as random_contrast,  # noqa: F401
)
from src.data.augmentation.geometric import (
    RandomElasticDeformation as random_elastic_deformation,  # noqa: F401
)
from src.data.augmentation.geometric import (
    RandomHorizontalFlip as random_horizontal_flip,  # noqa: F401
)
from src.data.augmentation.geometric import (
    RandomRotation as random_rotation,  # noqa: F401
)
from src.data.augmentation.geometric import (
    RandomVerticalFlip as random_vertical_flip,  # noqa: F401
)
