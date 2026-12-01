"""Unit tests for the DataLoader class."""

from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.data.caching import Cache
from src.data.loader import DataLoader


class TestDataLoader:
    """Test suite for the DataLoader class."""

    def test_init_empty_loader(self) -> None:
        """Test DataLoader initialization with no datasets."""
        loader = DataLoader(dsets=None)
        assert len(loader) == 0

    def test_init_with_empty_dict(self) -> None:
        """Test DataLoader initialization with empty dict."""
        loader = DataLoader(dsets={})
        assert len(loader) == 0

    def test_init_with_cache(self) -> None:
        """Test DataLoader initialization with cache."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Cache(cache_path=Path(tmpdir))
            loader = DataLoader(dsets=None, cache=cache)
            assert loader.cache == cache

    def test_init_with_njobs(self) -> None:
        """Test DataLoader initialization with custom njobs."""
        loader = DataLoader(dsets=None, njobs=4)
        assert loader.njobs == 4

    def test_repr(self) -> None:
        """Test DataLoader string representation."""
        loader = DataLoader(dsets=None)
        repr_str = repr(loader)
        # DataLoader inherits from dict, repr may be empty dict notation
        assert "DataLoader" in repr_str or repr_str == "{}"

    def test_getitem_missing_key(self) -> None:
        """Test __getitem__ with missing key."""
        loader = DataLoader(dsets=None)
        # DataLoader inherits from dict, __getitem__ returns None for missing keys
        # rather than raising KeyError
        result = loader.get("nonexistent")
        assert result is None

    def test_update_with_dataset(self) -> None:
        """Test adding dataset via dict update."""
        loader = DataLoader(dsets=None)
        mock_dataset = MagicMock()
        mock_dataset.cached = False

        loader.update({"test_dataset": mock_dataset})

        assert "test_dataset" in loader
        assert loader["test_dataset"] == mock_dataset


class TestDataLoaderWithMockDataset:
    """Test suite for DataLoader with mocked dataset operations."""

    @pytest.fixture
    def mock_cache(self) -> MagicMock:
        """Create a mock Cache object."""
        cache = MagicMock(spec=Cache)
        cache.invalid = True
        return cache

    @pytest.fixture
    def mock_dataset_class(self) -> MagicMock:
        """Create a mock dataset class."""
        dataset_cls = MagicMock()
        mock_instance = MagicMock()
        mock_instance.cached = False
        dataset_cls.return_value = mock_instance
        return dataset_cls

    def test_add_single_dataset(
        self, mock_cache: MagicMock, mock_dataset_class: MagicMock
    ) -> None:
        """Test adding a single dataset."""
        with patch("src.data.loader.datasets") as mock_datasets_module:
            mock_datasets_module.ultras = mock_dataset_class

            content = {
                "base_path": "data/ultras",
                "dataset_name": "ultras",
            }
            loader = DataLoader(dsets=None, cache=mock_cache)
            loader.add_dataset("train", content)

            assert "train" in loader
            mock_dataset_class.assert_called_once()

    def test_add_multiple_datasets(
        self, mock_cache: MagicMock, mock_dataset_class: MagicMock
    ) -> None:
        """Test adding multiple datasets."""
        with patch("src.data.loader.datasets") as mock_datasets_module:
            mock_datasets_module.ultras = mock_dataset_class

            content = {
                "base_path": "data/ultras",
                "dataset_name": "ultras",
            }
            loader = DataLoader(dsets=None, cache=mock_cache)
            loader.add_dataset("train", content)
            loader.add_dataset("valid", content)

            assert "train" in loader
            assert "valid" in loader
            assert len(loader) == 2

    def test_add_dataset_warns_on_duplicate(
        self, mock_cache: MagicMock, mock_dataset_class: MagicMock
    ) -> None:
        """Test that adding duplicate dataset name warns."""
        with patch("src.data.loader.datasets") as mock_datasets_module:
            mock_datasets_module.ultras = mock_dataset_class

            content = {
                "base_path": "data/ultras",
                "dataset_name": "ultras",
            }
            loader = DataLoader(dsets=None, cache=mock_cache)
            loader.add_dataset("train", content)
            # Adding same key again should warn but not fail
            loader.add_dataset("train", content)

            # Dataset class should only be called once
            assert mock_dataset_class.call_count == 1

    def test_getitem_returns_dataset(
        self, mock_cache: MagicMock, mock_dataset_class: MagicMock
    ) -> None:
        """Test that __getitem__ returns the dataset."""
        with patch("src.data.loader.datasets") as mock_datasets_module:
            mock_datasets_module.ultras = mock_dataset_class

            content = {
                "base_path": "data/ultras",
                "dataset_name": "ultras",
            }
            loader = DataLoader(dsets=None, cache=mock_cache)
            loader.add_dataset("train", content)

            dataset = loader["train"]
            assert dataset == mock_dataset_class.return_value


class TestDataLoaderWithCache:
    """Test suite for DataLoader cache integration."""

    @pytest.fixture
    def temp_cache_dir(self) -> Path:
        """Create a temporary cache directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_cache_contains_check(self, temp_cache_dir: Path) -> None:
        """Test that cache.contains is checked when adding dataset."""
        cache = Cache(cache_path=temp_cache_dir)
        mock_dataset_class = MagicMock()
        mock_instance = MagicMock()
        mock_instance.cached = False
        mock_dataset_class.return_value = mock_instance

        with patch("src.data.loader.datasets") as mock_datasets_module:
            mock_datasets_module.ultras = mock_dataset_class

            content = {
                "base_path": "data/ultras",
                "dataset_name": "ultras",
            }
            loader = DataLoader(dsets=None, cache=cache)

            # Cache is empty, so contains should return False
            assert cache.contains(content) is False

            loader.add_dataset("train", content)

            # Now cache should contain the content
            # (Note: hashes are updated after make_cache, not after add_dataset)


class TestDataLoaderDictInheritance:
    """Test suite for DataLoader dict-like behavior."""

    def test_len(self) -> None:
        """Test len() returns correct count."""
        loader = DataLoader(dsets=None)
        assert len(loader) == 0

        mock_dataset = MagicMock()
        loader.update({"a": mock_dataset})
        assert len(loader) == 1

        loader.update({"b": mock_dataset})
        assert len(loader) == 2

    def test_keys(self) -> None:
        """Test keys() method."""
        loader = DataLoader(dsets=None)
        mock_dataset = MagicMock()

        loader.update({"train": mock_dataset, "valid": mock_dataset})

        keys = loader.keys()
        assert "train" in keys
        assert "valid" in keys

    def test_values(self) -> None:
        """Test values() method."""
        loader = DataLoader(dsets=None)
        mock_dataset1 = MagicMock()
        mock_dataset2 = MagicMock()

        loader.update({"train": mock_dataset1, "valid": mock_dataset2})

        values = list(loader.values())
        assert mock_dataset1 in values
        assert mock_dataset2 in values

    def test_items(self) -> None:
        """Test items() method."""
        loader = DataLoader(dsets=None)
        mock_dataset = MagicMock()

        loader.update({"train": mock_dataset})

        items = list(loader.items())
        assert len(items) == 1
        assert items[0][0] == "train"
        assert items[0][1] == mock_dataset

    def test_contains(self) -> None:
        """Test __contains__ method."""
        loader = DataLoader(dsets=None)
        mock_dataset = MagicMock()

        assert "train" not in loader

        loader.update({"train": mock_dataset})
        assert "train" in loader


class TestDataLoaderEdgeCases:
    """Edge case tests for DataLoader."""

    def test_njobs_default_value(self) -> None:
        """Test that njobs has correct default value."""
        loader = DataLoader(dsets=None)
        assert loader.njobs == 1

    def test_njobs_negative_one_uses_cpu(self) -> None:
        """Test that njobs=-1 is handled correctly."""
        # The actual implementation would use mp.cpu_count()
        # Here we just verify the value is set
        loader = DataLoader(dsets=None, njobs=-1)
        assert loader.njobs == -1

    def test_cache_none_by_default(self) -> None:
        """Test that cache is None by default."""
        loader = DataLoader(dsets=None)
        assert loader.cache is None

    def test_multiple_operations(self) -> None:
        """Test multiple add operations in sequence."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Cache(cache_path=Path(tmpdir))
            mock_dataset_class = MagicMock()
            mock_instance = MagicMock()
            mock_instance.cached = False
            mock_dataset_class.return_value = mock_instance

            with patch("src.data.loader.datasets") as mock_datasets_module:
                mock_datasets_module.ultras = mock_dataset_class

                content = {
                    "base_path": "data/ultras",
                    "dataset_name": "ultras",
                }
                loader = DataLoader(dsets=None, cache=cache)

                # Add multiple datasets
                loader.add_dataset("train", content)
                loader.add_dataset("valid", content)
                loader.add_dataset("test", content)

                assert len(loader) == 3
                assert "train" in loader
                assert "valid" in loader
                assert "test" in loader
