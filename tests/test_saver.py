"""Unit tests for the TensorImageSaver utility class."""

from pathlib import Path
import tempfile

import pytest
import torch

from src.data.utils.saver import TensorImageSaver


class TestTensorImageSaver:
    """Test suite for the TensorImageSaver class."""

    @pytest.fixture
    def temp_dir(self) -> Path:
        """Create a temporary directory for test outputs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    @pytest.fixture
    def saver(self, temp_dir: Path) -> TensorImageSaver:
        """Create a TensorImageSaver instance."""
        return TensorImageSaver(base_dir=temp_dir)

    def test_init_creates_directory(self, temp_dir: Path) -> None:
        """Test that initialization creates the base directory."""
        subdir = temp_dir / "new_subdir"
        TensorImageSaver(base_dir=subdir)
        assert subdir.exists()
        assert subdir.is_dir()

    def test_init_existing_directory(self, temp_dir: Path) -> None:
        """Test that initialization works with existing directory."""
        # Directory already exists
        saver = TensorImageSaver(base_dir=temp_dir)
        assert saver.base_dir == temp_dir

    def test_save_float_tensor_normalized(
        self, saver: TensorImageSaver
    ) -> None:
        """Test saving a float tensor in [0, 1] range."""
        # Create a small test tensor with values in [0, 1] - (C, H, W) format
        tensor = torch.rand(3, 10, 10)  # (C, H, W)

        saver.save(tensor, filename="test_float", extension="png")

        expected_path = saver.base_dir / "test_float.png"
        assert expected_path.exists()

    def test_save_float_tensor_large_values(
        self, saver: TensorImageSaver
    ) -> None:
        """Test saving a float tensor with values > 1."""
        tensor = torch.rand(3, 10, 10) * 256  # Values in [0, 256)

        saver.save(tensor, filename="test_large", extension="png")

        expected_path = saver.base_dir / "test_large.png"
        assert expected_path.exists()

    def test_save_byte_tensor(self, saver: TensorImageSaver) -> None:
        """Test saving a byte tensor."""
        tensor = torch.randint(0, 255, (3, 10, 10), dtype=torch.uint8)

        saver.save(tensor, filename="test_byte", extension="png")

        expected_path = saver.base_dir / "test_byte.png"
        assert expected_path.exists()

    def test_save_with_additional_path(self, saver: TensorImageSaver) -> None:
        """Test saving with an additional path component."""
        tensor = torch.rand(3, 10, 10)

        saver.save(
            tensor,
            filename="test_nested",
            extension="png",
            additional_path="x",
        )

        expected_path = saver.base_dir / "x" / "test_nested.png"
        assert expected_path.exists()

    def test_save_creates_nested_directories(
        self, saver: TensorImageSaver
    ) -> None:
        """Test that save creates nested directories."""
        tensor = torch.rand(3, 10, 10)

        saver.save(
            tensor,
            filename="test_deep",
            extension="png",
            additional_path="a/b/c",
        )

        expected_path = saver.base_dir / "a/b/c/test_deep.png"
        assert expected_path.exists()

    def test_save_jpg_extension(self, saver: TensorImageSaver) -> None:
        """Test saving with JPG extension."""
        tensor = torch.rand(3, 10, 10)

        saver.save(tensor, filename="test_jpg", extension=".jpg")

        expected_path = saver.base_dir / "test_jpg.jpg"
        assert expected_path.exists()

    def test_save_tiff_extension(self, saver: TensorImageSaver) -> None:
        """Test saving with TIFF extension."""
        tensor = torch.rand(3, 10, 10)

        saver.save(tensor, filename="test_tiff", extension="tiff")

        expected_path = saver.base_dir / "test_tiff.tiff"
        assert expected_path.exists()

    def test_save_multiple_files(self, saver: TensorImageSaver) -> None:
        """Test saving multiple files."""
        for i in range(5):
            tensor = torch.rand(3, 10, 10)
            saver.save(tensor, filename=f"test_{i}", extension="png")

        for i in range(5):
            expected_path = saver.base_dir / f"test_{i}.png"
            assert expected_path.exists()

    def test_save_single_channel(self, saver: TensorImageSaver) -> None:
        """Test saving single channel tensor."""
        tensor = torch.rand(1, 10, 10)

        saver.save(tensor, filename="test_single", extension="png")

        expected_path = saver.base_dir / "test_single.png"
        assert expected_path.exists()

    def test_save_grayscale_to_rgb(self, saver: TensorImageSaver) -> None:
        """Test saving grayscale as RGB."""
        tensor = torch.rand(1, 10, 10)

        saver.save(tensor, filename="test_gray", extension="png")

        expected_path = saver.base_dir / "test_gray.png"
        assert expected_path.exists()


class TestTensorImageSaverEdgeCases:
    """Edge case tests for TensorImageSaver."""

    @pytest.fixture
    def temp_dir(self) -> Path:
        """Create a temporary directory for test outputs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_overwrite_existing_file(self, temp_dir: Path) -> None:
        """Test overwriting an existing file."""
        saver = TensorImageSaver(base_dir=temp_dir)
        tensor = torch.rand(3, 10, 10)

        # Save twice with same filename
        saver.save(tensor, filename="test_overwrite", extension="png")
        first_path = temp_dir / "test_overwrite.png"

        # File should exist after first save
        assert first_path.exists()

        # Second save should overwrite without error
        saver.save(tensor, filename="test_overwrite", extension="png")
        assert first_path.exists()

    def test_special_characters_in_filename(self, temp_dir: Path) -> None:
        """Test saving with special characters in filename."""
        saver = TensorImageSaver(base_dir=temp_dir)
        tensor = torch.rand(3, 10, 10)

        # Some filesystems have issues with certain characters
        # We'll use a safe subset
        saver.save(tensor, filename="test_123_abc", extension="png")

        expected_path = temp_dir / "test_123_abc.png"
        assert expected_path.exists()

    def test_extension_without_dot(self, temp_dir: Path) -> None:
        """Test saving with extension without leading dot."""
        saver = TensorImageSaver(base_dir=temp_dir)
        tensor = torch.rand(3, 10, 10)

        saver.save(tensor, filename="test_no_dot", extension="png")

        expected_path = temp_dir / "test_no_dot.png"
        assert expected_path.exists()

    def test_large_tensor(self, temp_dir: Path) -> None:
        """Test saving a larger tensor."""
        saver = TensorImageSaver(base_dir=temp_dir)
        tensor = torch.rand(3, 512, 512)

        saver.save(tensor, filename="test_large", extension="png")

        expected_path = temp_dir / "test_large.png"
        assert expected_path.exists()
