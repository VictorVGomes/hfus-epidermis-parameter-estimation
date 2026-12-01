"""Datasets module.

This module provides dataset classes for loading and processing
skin ultrasound measurements data in the ML pipeline.

Available Datasets:
    - ultras: Ultrasound image dataset

Example:
    Loading the ultras dataset:

        from src.data.datasets import ultras

        dataset = ultras(
            base_path="data/ultras",
            transforms=[...]
        )

Author:
    UNICAMP
"""

from .ultras.ultras import UltrasDataset as ultras  #  noqa: F401
from .ultrassompele.ultrassompele import (
    UltrassompeleDataset as ultrassompele,  #  noqa: F401
)
