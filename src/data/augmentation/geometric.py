"""Geometric augmentations for image data.

This module provides geometric transformations (flips, rotations) that are
applied to both input images and labels simultaneously to maintain alignment.

All augmentations in this module:
    - Accept x (input) and y (label) tensors
    - Apply the same transformation to both
    - Use random probability for stochastic behavior
"""

from typing import Sequence

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch import Tensor
import torch.nn.functional as F


class RandomHorizontalFlip:
    """Randomly flip images horizontally with given probability.

    Args:
        p: Probability of applying the flip (default: 0.5)

    Example:
        >>> flip = RandomHorizontalFlip(p=0.5)
        >>> x_flipped, y_flipped = flip(x, y)
    """

    def __init__(self, p: float = 0.5):
        if not 0 <= p <= 1:
            raise ValueError(f"Probability p must be in [0, 1], got {p}")
        self.p = p

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Apply random horizontal flip to both x and y.

        Args:
            x: Input tensor of shape [C, H, W]
            y: Label tensor of shape [C, H, W]

        Returns:
            Tuple of (x, y) after applying same flip to both
        """
        if torch.rand(1).item() < self.p:
            x = torch.flip(x, dims=[-1])
            y = torch.flip(y, dims=[-1])
        return x, y

    def __repr__(self) -> str:
        return f"RandomHorizontalFlip(p={self.p})"


class RandomVerticalFlip:
    """Randomly flip images vertically with given probability.

    Args:
        p: Probability of applying the flip (default: 0.5)

    Example:
        >>> flip = RandomVerticalFlip(p=0.5)
        >>> x_flipped, y_flipped = flip(x, y)
    """

    def __init__(self, p: float = 0.5):
        if not 0 <= p <= 1:
            raise ValueError(f"Probability p must be in [0, 1], got {p}")
        self.p = p

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Apply random vertical flip to both x and y.

        Args:
            x: Input tensor of shape [C, H, W]
            y: Label tensor of shape [C, H, W]

        Returns:
            Tuple of (x, y) after applying same flip to both
        """
        if torch.rand(1).item() < self.p:
            x = torch.flip(x, dims=[-2])
            y = torch.flip(y, dims=[-2])
        return x, y

    def __repr__(self) -> str:
        return f"RandomVerticalFlip(p={self.p})"


class RandomRotation:
    """Randomly rotate images within specified degree range.

    Args:
        degrees: Maximum rotation angle in degrees. Rotation will be
            uniformly sampled from [-degrees, +degrees].
        p: Probability of applying the rotation (default: 1.0)

    Example:
        >>> rot = RandomRotation(degrees=15)
        >>> x_rotated, y_rotated = rot(x, y)
    """

    def __init__(self, degrees: float, p: float = 1.0):
        if degrees < 0:
            raise ValueError(f"Degrees must be non-negative, got {degrees}")
        if not 0 <= p <= 1:
            raise ValueError(f"Probability p must be in [0, 1], got {p}")
        self.degrees = degrees
        self.p = p

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Apply random rotation to both x and y.

        Args:
            x: Input tensor of shape [C, H, W]
            y: Label tensor of shape [C, H, W]

        Returns:
            Tuple of (x, y) after applying same rotation to both
        """
        if torch.rand(1).item() >= self.p:
            return x, y

        # Sample random angle
        angle = torch.empty(1).uniform_(-self.degrees, self.degrees).item()

        # Convert to radians and create rotation matrix
        theta = torch.deg2rad(torch.tensor(angle))
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)

        # Rotation matrix for affine transform
        # [cos -sin  0]
        # [sin  cos  0]
        theta_matrix = torch.tensor(
            [[cos_theta, -sin_theta, 0], [sin_theta, cos_theta, 0]],
            dtype=x.dtype,
            device=x.device,
        ).unsqueeze(0)

        # Create sampling grid
        grid = F.affine_grid(
            theta_matrix, size=list(x.unsqueeze(0).shape), align_corners=False
        )

        # Apply to x (input) with bilinear interpolation
        x_rotated = F.grid_sample(
            x.unsqueeze(0).float(),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).squeeze(0)

        # Apply to y (label) with nearest neighbor to preserve discrete values
        y_rotated = F.grid_sample(
            y.unsqueeze(0).float(),
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        ).squeeze(0)

        return x_rotated, y_rotated

    def __repr__(self) -> str:
        return f"RandomRotation(degrees={self.degrees}, p={self.p})"


class Normalize:
    """Normalize input images using mean and standard deviation.

    Applies normalization to the input tensor (x) only, NOT to the label (y).
    This is typically used after augmentations to normalize the image data
    for neural network training.

    Args:
        mean: Mean values for each channel. Defaults to [0.485, 0.456, 0.406]
            (ImageNet mean).
        std: Standard deviation values for each channel. Defaults to
            [0.229, 0.224, 0.225] (ImageNet std).

    Example:
        >>> normalize = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        >>> x_normalized, y = normalize(x, y)
    """

    def __init__(
        self,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
    ):
        if mean is None:
            mean = [0.485, 0.456, 0.406]
        if std is None:
            std = [0.229, 0.224, 0.225]
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Apply normalization to input tensor x only.

        Args:
            x: Input tensor of shape [C, H, W]
            y: Label tensor of shape [C, H, W] (unchanged)

        Returns:
            Tuple of (normalized x, unchanged y)
        """
        mean = self.mean.to(x.device)
        std = self.std.to(x.device)

        x_normalized = (x - mean) / std
        return x_normalized, y

    def __repr__(self) -> str:
        return f"Normalize(mean={self.mean.flatten().tolist()}, std={self.std.flatten().tolist()})"


class RandomElasticDeformation:
    """Apply random elastic deformation to images and labels.

    Generates a smooth random displacement field by smoothing uniform
    noise with a Gaussian kernel, then uses grid_sample to warp both the
    image (bilinear) and the label (nearest neighbor). This is the single
    most impactful augmentation for medical image segmentation as it
    mimics natural anatomical variability.

    Args:
        alpha: Magnitude of deformation (pixel displacement scale).
        sigma: Smoothness of the displacement field (larger = smoother).
        p: Probability of applying the deformation.

    Example:
        >>> aug = RandomElasticDeformation(alpha=30, sigma=5, p=0.5)
        >>> x_aug, y_aug = aug(x, y)
    """

    def __init__(
        self, alpha: float = 30.0, sigma: float = 5.0, p: float = 0.5
    ) -> None:
        if not 0 <= p <= 1:
            raise ValueError(f"Probability p must be in [0, 1], got {p}")
        self.alpha = alpha
        self.sigma = sigma
        self.p = p

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Apply elastic deformation to both x and y.

        Args:
            x: Input tensor of shape [C, H, W].
            y: Label tensor of shape [C, H, W].

        Returns:
            Tuple of (deformed x, deformed y).
        """
        if torch.rand(1).item() >= self.p:
            return x, y

        C, H, W = x.shape

        # Random displacement field
        dx = torch.empty(1, 1, H, W).uniform_(-1, 1)
        dy = torch.empty(1, 1, H, W).uniform_(-1, 1)

        # Smooth with Gaussian kernel
        kernel_size = int(6 * self.sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_size = max(3, kernel_size)

        dx = F.avg_pool2d(
            dx,
            kernel_size=min(kernel_size, H, W) | 1,
            stride=1,
            padding=min(kernel_size, H, W) // 2,
        )
        dy = F.avg_pool2d(
            dy,
            kernel_size=min(kernel_size, H, W) | 1,
            stride=1,
            padding=min(kernel_size, H, W) // 2,
        )

        # Resize to (H, W) in case of padding mismatch
        dx = F.interpolate(
            dx, size=(H, W), mode="bilinear", align_corners=False
        )
        dy = F.interpolate(
            dy, size=(H, W), mode="bilinear", align_corners=False
        )

        # Scale displacement to [-alpha/W, alpha/W] in normalised coords
        dx = dx * (2.0 * self.alpha / W)
        dy = dy * (2.0 * self.alpha / H)

        # Build sampling grid
        base_grid = F.affine_grid(
            torch.eye(2, 3, dtype=x.dtype, device=x.device).unsqueeze(0),
            size=[1, C, H, W],
            align_corners=False,
        )  # (1, H, W, 2)

        displacement = torch.stack(
            [dx.squeeze(), dy.squeeze()], dim=-1
        )  # (H, W, 2)
        grid = base_grid + displacement.unsqueeze(0)

        x_aug = F.grid_sample(
            x.unsqueeze(0).float(),
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        ).squeeze(0)

        y_aug = F.grid_sample(
            y.unsqueeze(0).float(),
            grid,
            mode="nearest",
            padding_mode="reflection",
            align_corners=False,
        ).squeeze(0)

        return x_aug, y_aug

    def __repr__(self) -> str:
        return f"RandomElasticDeformation(alpha={self.alpha}, sigma={self.sigma}, p={self.p})"


class RandomBrightness:
    """Randomly adjust image brightness by a multiplicative factor.

    Multiplies all pixel values in x by a random factor drawn uniformly
    from [1 - max_delta, 1 + max_delta]. Only the image (x) is modified;
    the label (y) is returned unchanged.

    Args:
        max_delta: Maximum relative brightness change. E.g. 0.2 means ±20%.
        p: Probability of applying the transform.

    Example:
        >>> aug = RandomBrightness(max_delta=0.2, p=0.5)
        >>> x_aug, y = aug(x, y)
    """

    def __init__(self, max_delta: float = 0.2, p: float = 0.5) -> None:
        if max_delta < 0:
            raise ValueError("max_delta must be non-negative.")
        if not 0 <= p <= 1:
            raise ValueError(f"Probability p must be in [0, 1], got {p}")
        self.max_delta = max_delta
        self.p = p

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Apply random brightness adjustment to x only.

        Args:
            x: Input tensor of shape [C, H, W].
            y: Label tensor (unchanged).

        Returns:
            Tuple of (brightness-adjusted x, unchanged y).
        """
        if torch.rand(1).item() >= self.p:
            return x, y
        factor = (
            torch.empty(1)
            .uniform_(1 - self.max_delta, 1 + self.max_delta)
            .item()
        )
        return x * factor, y

    def __repr__(self) -> str:
        return f"RandomBrightness(max_delta={self.max_delta}, p={self.p})"


class RandomContrast:
    """Randomly adjust image contrast by stretching the pixel distribution.

    Computes the per-image mean and scales deviations from it by a random
    factor drawn from [1 - max_delta, 1 + max_delta]. Higher factors
    increase contrast; lower factors decrease it. Only x is modified.

    Args:
        max_delta: Maximum relative contrast change.
        p: Probability of applying the transform.

    Example:
        >>> aug = RandomContrast(max_delta=0.3, p=0.5)
        >>> x_aug, y = aug(x, y)
    """

    def __init__(self, max_delta: float = 0.3, p: float = 0.5) -> None:
        if max_delta < 0:
            raise ValueError("max_delta must be non-negative.")
        if not 0 <= p <= 1:
            raise ValueError(f"Probability p must be in [0, 1], got {p}")
        self.max_delta = max_delta
        self.p = p

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Apply random contrast adjustment to x only.

        Args:
            x: Input tensor of shape [C, H, W].
            y: Label tensor (unchanged).

        Returns:
            Tuple of (contrast-adjusted x, unchanged y).
        """
        if torch.rand(1).item() >= self.p:
            return x, y
        factor = (
            torch.empty(1)
            .uniform_(1 - self.max_delta, 1 + self.max_delta)
            .item()
        )
        mean = x.mean()
        return (x - mean) * factor + mean, y

    def __repr__(self) -> str:
        return f"RandomContrast(max_delta={self.max_delta}, p={self.p})"


class GetPreprocessingFn:
    """Get encoder-specific preprocessing function for normalization.

    This class retrieves the preprocessing function from segmentation_models_pytorch
    based on the encoder name and weights. It applies the encoder-specific normalization
    to input images only (x), not to labels (y).

    This transform does NOT affect the caching mechanism, as it is applied at runtime
    after data is loaded from cache, similar to augmentations.

    Args:
        encoder_name: Name of the encoder (e.g., 'resnet34', 'resnet101').
        encoder_weights: Pretrained weights for the encoder (e.g., 'imagenet').

    Example:
        >>> preprocess = GetPreprocessingFn(encoder_name='resnet101', encoder_weights='imagenet')
        >>> x_normalized, y = preprocess(x, y)
    """

    def __init__(self, encoder_name: str, encoder_weights: str = "imagenet"):
        self.encoder_name = encoder_name
        self.encoder_weights = encoder_weights
        # Get the preprocessing function from SMP
        self._preprocessing_fn = smp.encoders.get_preprocessing_fn(
            encoder_name, encoder_weights
        )

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Apply encoder-specific preprocessing normalization to input tensor x only.

        Args:
            x: Input tensor of shape [C, H, W]
            y: Label tensor of shape [C, H, W] (unchanged)

        Returns:
            Tuple of (normalized x, unchanged y)
        """
        # Convert tensor to numpy for SMP preprocessing
        x_np = x.cpu().numpy()

        # SMP's preprocess_input expects channels last format (H, W, C)
        # PyTorch tensors are in channels first format (C, H, W), so we need to transpose
        x_np_transposed = x_np.transpose(1, 2, 0)

        # Apply SMP preprocessing
        x_normalized = self._preprocessing_fn(x_np_transposed)

        # Convert back to channels first format (C, H, W) for PyTorch
        x_normalized = x_normalized.transpose(2, 0, 1)
        # Convert to float32 to match model expectations
        x_normalized = torch.from_numpy(x_normalized.astype(np.float32))

        return x_normalized, y

    def __repr__(self) -> str:
        return f"GetPreprocessingFn(encoder_name={self.encoder_name}, encoder_weights={self.encoder_weights})"
