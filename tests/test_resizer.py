"""Unit tests for the ImageResizer transform class."""

import torch

from src.data.transforms.resizer import ImageResizer


class TestImageResizer:
    """Test suite for the ImageResizer class."""

    def test_init_default_method(self) -> None:
        """Test ImageResizer initialization with default method."""
        resizer = ImageResizer()
        assert resizer.method == "bilinear"

    def test_init_custom_method(self) -> None:
        """Test ImageResizer initialization with custom method."""
        resizer = ImageResizer(method="nearest")
        assert resizer.method == "nearest"

    def test_call_resizes_correctly(self) -> None:
        """Test that __call__ resizes image to specified dimensions."""
        # Create a 100x100 test image with 3 channels in (C, H, W) format
        channels = 3
        original_size = 100
        target_width = 50
        target_height = 75

        image = torch.rand(channels, original_size, original_size)  # (C, H, W)
        resizer = ImageResizer()

        resized = resizer(image, width=target_width, height=target_height)

        # Output should be (channels, height, width) = (3, 75, 50)
        assert resized.shape == (channels, target_height, target_width)

    def test_resize_bilinear(self) -> None:
        """Test resizing with bilinear interpolation."""
        image = torch.rand(3, 100, 100)  # (C, H, W)
        resizer = ImageResizer(method="bilinear")

        resized = resizer(image, width=50, height=50)

        assert resized.shape == (3, 50, 50)

    def test_resize_nearest(self) -> None:
        """Test resizing with nearest neighbor interpolation."""
        image = torch.rand(3, 100, 100)  # (C, H, W)
        resizer = ImageResizer(method="nearest")

        resized = resizer(image, width=50, height=50)

        assert resized.shape == (3, 50, 50)

    def test_resize_bicubic(self) -> None:
        """Test resizing with bicubic interpolation."""
        image = torch.rand(3, 100, 100)  # (C, H, W)
        resizer = ImageResizer(method="bicubic")

        resized = resizer(image, width=50, height=50)

        assert resized.shape == (3, 50, 50)

    def test_resize_upscale(self) -> None:
        """Test upscaling an image."""
        image = torch.rand(3, 50, 50)  # (C, H, W)
        resizer = ImageResizer()

        resized = resizer(image, width=100, height=100)

        assert resized.shape == (3, 100, 100)

    def test_resize_downscale(self) -> None:
        """Test downscaling an image."""
        image = torch.rand(3, 200, 200)  # (C, H, W)
        resizer = ImageResizer()

        resized = resizer(image, width=50, height=50)

        assert resized.shape == (3, 50, 50)

    def test_resize_preserves_values(self) -> None:
        """Test that resizing preserves value ranges."""
        # Create image with known values
        image = torch.zeros(3, 100, 100)
        image[0, 50, 50] = 1.0  # Set a single pixel in first channel

        resizer = ImageResizer()
        resized = resizer(image, width=100, height=100)

        # Values should still be in [0, 1] range
        assert resized.min() >= 0.0
        assert resized.max() <= 1.0

    def test_resize_single_channel(self) -> None:
        """Test resizing single channel image."""
        image = torch.rand(1, 100, 100)  # (C, H, W)
        resizer = ImageResizer()

        resized = resizer(image, width=50, height=50)

        # Should maintain single channel
        assert resized.shape == (1, 50, 50)

    def test_resize_four_channels(self) -> None:
        """Test resizing 4-channel image (RGBA)."""
        image = torch.rand(4, 100, 100)  # (C, H, W)
        resizer = ImageResizer()

        resized = resizer(image, width=50, height=50)

        assert resized.shape == (4, 50, 50)

    def test_resize_non_square(self) -> None:
        """Test resizing non-square image."""
        image = torch.rand(3, 100, 200)  # (C, H, W)
        resizer = ImageResizer()

        resized = resizer(image, width=50, height=100)

        # (C, height, width) = (3, 100, 50)
        assert resized.shape == (3, 100, 50)


class TestImageResizerEdgeCases:
    """Edge case tests for ImageResizer."""

    def test_minimal_size(self) -> None:
        """Test resizing to minimal size."""
        image = torch.rand(3, 10, 10)  # (C, H, W)
        resizer = ImageResizer()

        resized = resizer(image, width=1, height=1)

        assert resized.shape == (3, 1, 1)

    def test_large_resize(self) -> None:
        """Test resizing to very large dimensions."""
        image = torch.rand(3, 50, 50)  # (C, H, W)
        resizer = ImageResizer()

        resized = resizer(image, width=1000, height=1000)

        assert resized.shape == (3, 1000, 1000)

    def test_equal_dimensions(self) -> None:
        """Test resizing to same dimensions."""
        image = torch.rand(3, 100, 100)  # (C, H, W)
        resizer = ImageResizer()

        resized = resizer(image, width=100, height=100)

        assert resized.shape == (3, 100, 100)

    def test_as_callable(self) -> None:
        """Test that ImageResizer is callable."""
        resizer = ImageResizer()
        assert callable(resizer)
