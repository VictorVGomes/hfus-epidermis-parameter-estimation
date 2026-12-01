"""Utils module.

This module provides utility classes and functions for data handling
in the skin ultrasound measurements estimation pipeline.

Available Utilities:
    - TensorImageSaver: Save PyTorch tensors as image files

Example:
    Using TensorImageSaver to save processed images:

        from src.data.utils import TensorImageSaver

        saver = TensorImageSaver(base_dir="output/images")
        saver.save(tensor, filename="sample", extension="png")

Author:
    UNICAMP
"""

from src.data.utils.saver import TensorImageSaver  # noqa: F401
