"""Unit tests for the BaseDataset and UltrasDataset classes."""

from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import pytest
import torch

from src.data.datasets.base import BaseDataset
from src.data.datasets.ultras.ultras import UltrasDataset


class TestBaseDataset:
    """Test suite for the BaseDataset abstract class."""

    def test_base_dataset_is_abstract(self) -> None:
        """Test that BaseDataset cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseDataset()

    def test_base_dataset_has_abstract_properties(self) -> None:
        """Test that BaseDataset has abstract property n."""
        # Check that n is an abstract property
        assert hasattr(BaseDataset, "n")

    def test_base_dataset_has_abstract_method_make_cache(self) -> None:
        """Test that BaseDataset has abstract method make_cache."""
        assert hasattr(BaseDataset, "make_cache")
        assert callable(BaseDataset.make_cache)

    def test_base_dataset_has_len_method(self) -> None:
        """Test that BaseDataset has __len__ method."""
        assert hasattr(BaseDataset, "__len__")
        assert callable(BaseDataset.__len__)

    def test_base_dataset_has_repr_method(self) -> None:
        """Test that BaseDataset has __repr__ method."""
        assert hasattr(BaseDataset, "__repr__")
        assert callable(BaseDataset.__repr__)

    def test_concrete_implementation_len(self) -> None:
        """Test that concrete implementation can define __len__."""

        class ConcreteDataset(BaseDataset):
            def __init__(self, n: int):
                self._n = n

            @property
            def n(self) -> int:
                return self._n

            def make_cache(self) -> None:
                pass

        dataset = ConcreteDataset(n=42)
        assert len(dataset) == 42


class TestUltrasDataset:
    """Test suite for the UltrasDataset class."""

    @pytest.fixture
    def temp_image_dir(self) -> Path:
        """Create a temporary directory with test images."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    @pytest.fixture
    def sample_images(self, temp_image_dir: Path) -> None:
        """Create sample x and y images in the temp directory."""
        # Create x and y subdirectories
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        # Create some sample images
        for i in range(5):
            img_array = np.random.randint(
                0, 255, (100, 100, 3), dtype=np.uint8
            )
            Image.fromarray(img_array).save(x_dir / f"sample_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"sample_{i}.png")

    def test_init_basic(self, temp_image_dir: Path) -> None:
        """Test UltrasDataset initialization with basic parameters."""
        # Create images first
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(3):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"img_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"img_{i}.png")

        dataset = UltrasDataset(base_path=temp_image_dir)

        assert dataset.n == 3
        assert dataset.base_path == temp_image_dir
        assert dataset.cached is False

    def test_init_with_transforms(self, temp_image_dir: Path) -> None:
        """Test UltrasDataset initialization with transforms."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(2):
            img_array = np.random.randint(
                0, 255, (100, 100, 3), dtype=np.uint8
            )
            Image.fromarray(img_array).save(x_dir / f"img_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"img_{i}.png")

        transforms = [
            {
                "name": "resize",
                "init_args": {},
                "call_args": {"width": 50, "height": 50},
            }
        ]
        dataset = UltrasDataset(
            base_path=temp_image_dir, transforms=transforms
        )

        assert dataset.transforms == transforms

    def test_init_with_keep_ids(self, temp_image_dir: Path) -> None:
        """Test UltrasDataset initialization with keep_ids filter."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(5):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"img_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"img_{i}.png")

        # Only keep specific ids
        keep_ids = {"img_0", "img_2", "img_4"}
        dataset = UltrasDataset(base_path=temp_image_dir, keep_ids=keep_ids)

        assert dataset.n == 3

    def test_n_property(self, temp_image_dir: Path) -> None:
        """Test UltrasDataset n property returns correct count."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(7):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"sample_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"sample_{i}.png")

        dataset = UltrasDataset(base_path=temp_image_dir)
        assert dataset.n == 7

    def test_len(self, temp_image_dir: Path) -> None:
        """Test __len__ returns correct count."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(10):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"img_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"img_{i}.png")

        dataset = UltrasDataset(base_path=temp_image_dir)
        assert len(dataset) == 10

    def test_getitem(self, temp_image_dir: Path) -> None:
        """Test __getitem__ returns DataPair."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(3):
            img_array = np.random.randint(
                0, 255, (100, 100, 3), dtype=np.uint8
            )
            Image.fromarray(img_array).save(x_dir / f"test_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"test_{i}.png")

        dataset = UltrasDataset(base_path=temp_image_dir)
        pair = dataset[0]

        # Should return a Pair namedtuple with x and y tensors
        assert hasattr(pair, "x")
        assert hasattr(pair, "y")
        assert isinstance(pair.x, torch.Tensor)
        assert isinstance(pair.y, torch.Tensor)
        assert pair.x.shape == pair.y.shape

    def test_getitem_with_index(self, temp_image_dir: Path) -> None:
        """Test __getitem__ works with different indices."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(5):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"img_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"img_{i}.png")

        dataset = UltrasDataset(base_path=temp_image_dir)

        # Test first, middle, and last indices
        for idx in [0, 2, 4]:
            pair = dataset[idx]
            assert pair is not None

    def test_repr(self, temp_image_dir: Path) -> None:
        """Test __repr__ returns correct string."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(4):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"img_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"img_{i}.png")

        dataset = UltrasDataset(base_path=temp_image_dir)
        repr_str = repr(dataset)

        assert "UltrasDataset" in repr_str
        assert "4" in repr_str  # n samples

    def test_iteration(self, temp_image_dir: Path) -> None:
        """Test that dataset can be iterated."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(3):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"img_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"img_{i}.png")

        dataset = UltrasDataset(base_path=temp_image_dir)

        count = 0
        for pair in dataset:
            assert hasattr(pair, "x")
            assert hasattr(pair, "y")
            count += 1

        assert count == 3

    def test_pair_files(self, temp_image_dir: Path) -> None:
        """Test that paired_files dictionary is populated correctly."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(2):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"test_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"test_{i}.png")

        dataset = UltrasDataset(base_path=temp_image_dir)

        assert len(dataset.paired_files) == 2
        assert "test_0" in dataset.paired_files
        assert "test_1" in dataset.paired_files


class TestUltrasDatasetEdgeCases:
    """Edge case tests for UltrasDataset."""

    @pytest.fixture
    def temp_image_dir(self) -> Path:
        """Create a temporary directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_empty_dataset(self, temp_image_dir: Path) -> None:
        """Test UltrasDataset with no images."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        dataset = UltrasDataset(base_path=temp_image_dir)

        assert dataset.n == 0
        assert len(dataset) == 0

    def test_mismatched_files(self, temp_image_dir: Path) -> None:
        """Test that UltrasDataset requires matching x and y files.

        Note: If x files exist without corresponding y files, the dataset
        initialization will fail with FileNotFoundError. This is expected
        behavior - the dataset requires all pairs to be complete.
        """
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        # Only create x files, no y files
        for i in range(3):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"img_{i}.png")

        # Should raise FileNotFoundError because y files don't exist
        with pytest.raises(FileNotFoundError):
            UltrasDataset(base_path=temp_image_dir)

    def test_partial_matching(self, temp_image_dir: Path) -> None:
        """Test that UltrasDataset requires all pairs to match.

        Note: If some x files don't have corresponding y files,
        the dataset initialization will fail. This is expected behavior.
        """
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        # Create some matching and some non-matching files
        for i in range(5):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"match_{i}.png")

        # Only create y files for first 3
        for i in range(3):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(y_dir / f"match_{i}.png")

        # Should raise FileNotFoundError because match_3 and match_4 don't have y files
        with pytest.raises(FileNotFoundError):
            UltrasDataset(base_path=temp_image_dir)

    def test_custom_extension(self, temp_image_dir: Path) -> None:
        """Test dataset with custom file extension."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(2):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"img_{i}.jpg")
            Image.fromarray(img_array).save(y_dir / f"img_{i}.jpg")

        # Default extension is .png, so this should find 0
        dataset = UltrasDataset(base_path=temp_image_dir)
        assert dataset.n == 0

    def test_cached_flag(self, temp_image_dir: Path) -> None:
        """Test that cached flag is properly set."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(2):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"img_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"img_{i}.png")

        # Default cached should be False
        dataset = UltrasDataset(base_path=temp_image_dir)
        assert dataset.cached is False

        # Creating with cached=True should work
        cached_dataset = UltrasDataset(base_path=temp_image_dir, cached=True)
        assert cached_dataset.cached is True


class TestUltrasDatasetIntegration:
    """Integration tests for UltrasDataset."""

    @pytest.fixture
    def temp_image_dir(self) -> Path:
        """Create a temporary directory with test images."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_multiple_getitem_calls(self, temp_image_dir: Path) -> None:
        """Test that multiple __getitem__ calls work correctly."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(3):
            img_array = np.random.randint(
                0, 255, (100, 100, 3), dtype=np.uint8
            )
            Image.fromarray(img_array).save(x_dir / f"img_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"img_{i}.png")

        dataset = UltrasDataset(base_path=temp_image_dir)

        # Get same item multiple times
        pair1 = dataset[0]
        pair2 = dataset[0]

        # Should return equal tensors
        assert torch.allclose(pair1.x, pair2.x)
        assert torch.allclose(pair1.y, pair2.y)

    def test_getitem_order(self, temp_image_dir: Path) -> None:
        """Test that __getitem__ returns items in order."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        # Create images with names that sort in a specific order
        for i in range(5):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"{i:02d}.png")
            Image.fromarray(img_array).save(y_dir / f"{i:02d}.png")

        dataset = UltrasDataset(base_path=temp_image_dir)

        # UIDs should be sorted
        assert dataset.uids == ["00", "01", "02", "03", "04"]

    def test_dataset_name_default(self, temp_image_dir: Path) -> None:
        """Test that dataset_name defaults to 'ultras'."""
        x_dir = temp_image_dir / "x"
        y_dir = temp_image_dir / "y"
        x_dir.mkdir()
        y_dir.mkdir()

        for i in range(2):
            img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            Image.fromarray(img_array).save(x_dir / f"img_{i}.png")
            Image.fromarray(img_array).save(y_dir / f"img_{i}.png")

        dataset = UltrasDataset(base_path=temp_image_dir)

        assert dataset.dataset_name == "ultras"
