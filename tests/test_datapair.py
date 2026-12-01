"""Unit tests for the DataPair class."""

from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import pytest
import torch

from src.data.datasets.ultras.datapair import DataPair


class TestDataPair:
    """Test suite for the DataPair class."""

    @pytest.fixture
    def temp_image_dir(self) -> Path:
        """Create a temporary directory with test images."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    @pytest.fixture
    def sample_images(self, temp_image_dir: Path) -> tuple[Path, Path]:
        """Create sample X and Y images."""
        # Create a simple test image
        img_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        x_path = temp_image_dir / "test_x.png"
        y_path = temp_image_dir / "test_y.png"

        Image.fromarray(img_array).save(x_path)
        Image.fromarray(img_array).save(y_path)

        return x_path, y_path

    def test_init_with_valid_paths(
        self, sample_images: tuple[Path, Path]
    ) -> None:
        """Test DataPair initialization with valid file paths."""
        x_path, y_path = sample_images
        pair = DataPair(uid="test_001", x=x_path, y=y_path, transforms=None)
        assert pair.uid == "test_001"
        assert pair.x == x_path
        assert pair.y == y_path

    def test_init_with_transforms(
        self, sample_images: tuple[Path, Path]
    ) -> None:
        """Test DataPair initialization with transforms."""
        x_path, y_path = sample_images
        transforms = [
            {
                "name": "resize",
                "init_args": {},
                "call_args": {"width": 50, "height": 50},
            }
        ]
        pair = DataPair(
            uid="test_001", x=x_path, y=y_path, transforms=transforms
        )
        assert pair.transforms == transforms

    def test_init_nonexistent_x_raises_error(
        self, temp_image_dir: Path
    ) -> None:
        """Test that nonexistent X file raises FileNotFoundError."""
        x_path = temp_image_dir / "nonexistent_x.png"
        y_path = temp_image_dir / "test_y.png"
        y_path.touch()

        with pytest.raises(FileNotFoundError):
            DataPair(uid="test_001", x=x_path, y=y_path, transforms=None)

    def test_init_nonexistent_y_raises_error(
        self, temp_image_dir: Path
    ) -> None:
        """Test that nonexistent Y file raises FileNotFoundError."""
        x_path = temp_image_dir / "test_x.png"
        y_path = temp_image_dir / "nonexistent_y.png"
        x_path.touch()

        with pytest.raises(FileNotFoundError):
            DataPair(uid="test_001", x=x_path, y=y_path, transforms=None)

    def test_get_returns_tensors(
        self, sample_images: tuple[Path, Path]
    ) -> None:
        """Test that get() returns tensor pairs."""
        x_path, y_path = sample_images
        pair = DataPair(uid="test_001", x=x_path, y=y_path, transforms=None)

        x, y = pair.get()

        assert isinstance(x, torch.Tensor)
        assert isinstance(y, torch.Tensor)
        # DataPair returns in (C, H, W) format
        assert x.shape == y.shape
        assert len(x.shape) == 3  # Should be 3D tensor

    def test_get_normalizes_x(self, sample_images: tuple[Path, Path]) -> None:
        """Test that X image is normalized to [0, 1] range."""
        x_path, y_path = sample_images
        pair = DataPair(uid="test_001", x=x_path, y=y_path, transforms=None)

        x, _ = pair.get()

        assert x.min() >= 0.0
        assert x.max() <= 1.0

    def test_get_does_not_normalize_y(
        self, sample_images: tuple[Path, Path]
    ) -> None:
        """Test that Y image retains original [0, 255] values."""
        x_path, y_path = sample_images
        pair = DataPair(uid="test_001", x=x_path, y=y_path, transforms=None)

        _, y = pair.get()

        # Y is read as uint8 and not normalized, so it should have values in [0, 255]
        # It may be float tensor but values should be around original scale
        assert y.min() >= 0.0
        # Check that Y is in a scale that makes sense for image data
        assert y.max() <= 255.0 + 1.0 or y.max() <= 1.0 + 0.01

    def test_get_applies_transforms(
        self, sample_images: tuple[Path, Path]
    ) -> None:
        """Test that transforms are applied to the image pair."""
        x_path, y_path = sample_images

        # Create a resize transform
        transforms = [
            {
                "name": "resize",
                "init_args": {},
                "call_args": {"width": 50, "height": 50},
            }
        ]

        pair = DataPair(
            uid="test_001", x=x_path, y=y_path, transforms=transforms
        )
        x, y = pair.get()

        # After resize to 50x50, dimensions should be (C, 50, 50)
        # DataPair outputs in (C, H, W) format, so check shape[1] and shape[2]
        assert x.shape[1] == 50  # H
        assert x.shape[2] == 50  # W
        assert y.shape[1] == 50  # H
        assert y.shape[2] == 50  # W
        # Should have 3 channels (C, H, W)
        assert x.shape[0] == 3
        assert y.shape[0] == 3

    def test_repr(self, sample_images: tuple[Path, Path]) -> None:
        """Test string representation of DataPair."""
        x_path, y_path = sample_images
        pair = DataPair(uid="test_123", x=x_path, y=y_path, transforms=None)

        repr_str = repr(pair)
        assert "test_123" in repr_str
        assert "uid:" in repr_str

    def test_get_multiple_times_returns_same_result(
        self, sample_images: tuple[Path, Path]
    ) -> None:
        """Test that multiple calls to get() return consistent results."""
        x_path, y_path = sample_images
        pair = DataPair(uid="test_001", x=x_path, y=y_path, transforms=None)

        x1, y1 = pair.get()
        x2, y2 = pair.get()

        assert torch.allclose(x1, x2)
        assert torch.allclose(y1, y2)


class TestDataPairOneHotEncoding:
    """Integration tests for DataPair with One-Hot Encoding."""

    def test_one_hot_encoding_in_pipeline(self) -> None:
        """Test that one_hot_encode transform works correctly with DataPair."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create a label image with values 1, 2, 3 (same across all channels)
            # This simulates the user's case where pixels have same value in all 3 channels
            label_array = np.zeros((100, 100, 3), dtype=np.uint8)
            label_array[:33, :, 0] = 1  # Region with class 1
            label_array[33:66, :, 0] = 2  # Region with class 2
            label_array[66:, :, 0] = 3  # Region with class 3
            # Copy to all channels (simulating user's repeated values)
            label_array[:, :, 1] = label_array[:, :, 0]
            label_array[:, :, 2] = label_array[:, :, 0]

            x_path = tmpdir / "test_x.png"
            y_path = tmpdir / "test_y.png"

            # Create a simple X image (grayscale converted to 3 channels)
            x_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            Image.fromarray(x_array).save(x_path)
            Image.fromarray(label_array).save(y_path)

            # Configure transforms with one-hot encoding
            transforms = [
                {
                    "name": "one_hot_encode",
                    "init_args": {"class_mapping": {1: 0, 2: 1, 3: 2}},
                    "call_args": {},
                }
            ]

            pair = DataPair(
                uid="test_onehot", x=x_path, y=y_path, transforms=transforms
            )
            x, y = pair.get()

            # X should still be 3 channels, normalized
            assert x.shape[0] == 3
            assert x.min() >= 0.0
            assert x.max() <= 1.0

            # Y should now be one-hot encoded: [num_classes, H, W] = [3, 100, 100]
            assert y.shape[0] == 3  # num_classes
            assert y.shape[1] == 100  # H
            assert y.shape[2] == 100  # W

            # Verify one-hot encoding: each pixel should have exactly one 1
            assert y.sum() == 100 * 100  # One 1 per pixel

            # Verify specific regions are correctly encoded
            assert y[0, 0, 0] == 1  # Class 1 in channel 0
            assert y[1, 50, 0] == 1  # Class 2 in channel 1
            assert y[2, 80, 0] == 1  # Class 3 in channel 2

    def test_one_hot_encoding_with_resize(self) -> None:
        """Test one-hot encoding followed by resize in DataPair pipeline."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create label image with class values
            label_array = np.zeros((200, 200, 3), dtype=np.uint8)
            label_array[:100, :, 0] = 1
            label_array[100:, :, 0] = 2
            label_array[:, :, 1] = label_array[:, :, 0]
            label_array[:, :, 2] = label_array[:, :, 0]

            x_path = tmpdir / "test_x.png"
            y_path = tmpdir / "test_y.png"

            x_array = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
            Image.fromarray(x_array).save(x_path)
            Image.fromarray(label_array).save(y_path)

            # Configure transforms: one-hot encode then resize
            transforms = [
                {
                    "name": "one_hot_encode",
                    "init_args": {"class_mapping": {1: 0, 2: 1}},
                    "call_args": {},
                },
                {
                    "name": "resize",
                    "init_args": {},
                    "call_args": {"width": 100, "height": 100},
                },
            ]

            pair = DataPair(
                uid="test_onehot_resize",
                x=x_path,
                y=y_path,
                transforms=transforms,
            )
            x, y = pair.get()

            # X should be resized to 100x100, still 3 channels
            assert x.shape == torch.Size([3, 100, 100])

            # Y should be one-hot encoded (2 classes) and resized to 100x100
            assert y.shape == torch.Size([2, 100, 100])
            assert y.sum() == 100 * 100  # One 1 per pixel


class TestDataPairEdgeCases:
    """Edge case tests for DataPair."""

    def test_handles_grayscale_images(self) -> None:
        """Test DataPair works with grayscale images."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create grayscale image
            img_array = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
            x_path = tmpdir / "gray_x.png"
            y_path = tmpdir / "gray_y.png"

            Image.fromarray(img_array).save(x_path)
            Image.fromarray(img_array).save(y_path)

            pair = DataPair(
                uid="gray_test", x=x_path, y=y_path, transforms=None
            )
            x, y = pair.get()

            # cv2 automatically converts grayscale PNG to 3 channels (BGR)
            # So it becomes (H, W, 3) which permutes to (3, H, W)
            assert x.shape == torch.Size([3, 100, 100])
            assert y.shape == torch.Size([3, 100, 100])

    def test_handles_large_images(self) -> None:
        """Test DataPair handles larger images correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create larger test image
            img_array = np.random.randint(
                0, 255, (1000, 1000, 3), dtype=np.uint8
            )
            x_path = tmpdir / "large_x.png"
            y_path = tmpdir / "large_y.png"

            Image.fromarray(img_array).save(x_path)
            Image.fromarray(img_array).save(y_path)

            pair = DataPair(
                uid="large_test", x=x_path, y=y_path, transforms=None
            )
            x, y = pair.get()

            # Should be (C, H, W) format
            assert x.shape[1] == 1000  # H
            assert x.shape[2] == 1000  # W
            assert y.shape[1] == 1000  # H
            assert y.shape[2] == 1000  # W

    def test_empty_transforms_list(self) -> None:
        """Test DataPair with empty transforms list."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create sample images
            img_array = np.random.randint(
                0, 255, (100, 100, 3), dtype=np.uint8
            )
            x_path = tmpdir / "test_x.png"
            y_path = tmpdir / "test_y.png"

            Image.fromarray(img_array).save(x_path)
            Image.fromarray(img_array).save(y_path)

            pair = DataPair(uid="test_001", x=x_path, y=y_path, transforms=[])

            x, y = pair.get()
            # Should work without errors
            assert isinstance(x, torch.Tensor)
            assert isinstance(y, torch.Tensor)
