from pathlib import Path

import torch
import torchvision.transforms as transforms


class TensorImageSaver:
    """Save PyTorch tensors as images with specified extensions."""

    def __init__(self, base_dir: str):
        """
        Initialize the saver.

        Args:
            base_dir: Directory where images will be saved
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        tensor: torch.Tensor,
        filename: str,
        extension: str = "png",
        additional_path: str | None = None,
    ) -> None:
        """
        Save a PyTorch tensor as an image.

        Args:
            tensor: PyTorch tensor of shape (W, H, C) with values in [0, 1] or [0, 255]
            filename: Name of the file (without extension)
            extension: Image extension (png, jpg, tiff, etc.)
            additional_path: Additional path.
        """
        extension = extension.replace(".", "")
        # Convert to PIL Image
        if tensor.dtype == torch.float32 or tensor.dtype == torch.float64:
            # Normalize to [0, 255] if in [0, 1] range
            if tensor.max() <= 1.0:
                tensor = (tensor * 255).byte()
            else:
                tensor = tensor.byte()

        # Convert from PyTorch tensor to numpy
        if tensor.is_cuda:
            tensor = tensor.cpu()

        # Handle tensor dimensions
        # ToPILImage expects (C, H, W) format, which is the standard PyTorch format
        # No permutation needed if tensor is in (C, H, W) format

        # Convert to PIL Image
        img = transforms.ToPILImage()(tensor)

        # Save image
        filepath = (
            self.base_dir / additional_path
            if additional_path
            else self.base_dir
        )
        filepath.mkdir(exist_ok=True, parents=True)
        filepath /= f"{filename}.{extension}"
        img.save(filepath)
