"""Ultrassompele dataset module.

This module provides the UltrassompeleDataset class for loading and processing
ultrasound skin measurement images from the ultrassompele dataset.

The dataset expects the following directory structure:
    base_path/
    └── *.tif  # Ultrasound images (x values only, no y/labels)

Each image is an ultrasound of skin tissue.

Example:
    Loading the ultrassompele dataset:

        from src.data.datasets.ultrassompele import UltrassompeleDataset

        dataset = UltrassompeleDataset(
            base_path="data/ultrassompele",
            transforms=[{"name": "resize", "init_args": {}, "call_args": {"width": 512, "height": 512}}]
        )

Author:
    UNICAMP
"""

from .datasingleton import DataSingleton, Singleton
from .ultrassompele import UltrassompeleDataset

__all__ = ["UltrassompeleDataset", "DataSingleton", "Singleton"]
