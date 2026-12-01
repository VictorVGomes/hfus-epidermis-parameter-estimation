"""Ultras dataset module.

This module provides the UltrasDataset class for loading and processing
ultrasound skin measurement images.

The dataset expects the following directory structure:
    base_path/
    ├── x/  # Input ultrasound images
    └── y/  # Target/label images

Each image in x/ should have a corresponding image in y/ with the same filename.

Example:
    Loading the ultras dataset:

        from src.data.datasets.ultras import UltrasDataset

        dataset = UltrasDataset(
            base_path="data/ultras",
            transforms=[{"name": "resize", "init_args": {}, "call_args": {"width": 512, "height": 512}}]
        )

Author:
    UNICAMP
"""
