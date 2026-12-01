"""Unit tests for the caching module."""

from pathlib import Path
import tempfile
from unittest.mock import MagicMock

from src.data.caching import Cache


class TestCache:
    """Test suite for the Cache class."""

    def test_init_with_none_cache_path(self) -> None:
        """Test that Cache initializes correctly with None cache path."""
        cache = Cache(cache_path=None)
        assert cache.invalid is True
        assert cache.cache_path is None

    def test_init_with_valid_cache_path(self) -> None:
        """Test that Cache initializes correctly with a valid path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Cache(cache_path=Path(tmpdir))
            assert cache.invalid is False
            assert cache.cache_path == Path(tmpdir)
            assert cache.cache_path.exists()

    def test_init_creates_cache_directory(self) -> None:
        """Test that Cache creates the cache directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "new_cache_dir"
            Cache(cache_path=cache_path)
            assert cache_path.exists()
            assert cache_path.is_dir()

    def test_get_hash_consistency(self) -> None:
        """Test that get_hash returns consistent results for same content."""
        content = {"key": "value", "number": 42}
        hash1 = Cache.get_hash(content)
        hash2 = Cache.get_hash(content)
        assert hash1 == hash2

    def test_get_hash_uniqueness(self) -> None:
        """Test that different content produces different hashes."""
        content1 = {"key": "value1"}
        content2 = {"key": "value2"}
        hash1 = Cache.get_hash(content1)
        hash2 = Cache.get_hash(content2)
        assert hash1 != hash2

    def test_get_hash_format(self) -> None:
        """Test that get_hash returns properly formatted hash."""
        content = {"test": "content"}
        hash_result = Cache.get_hash(content)
        assert hash_result.startswith("dataset-")
        # SHA256 produces 64 hex characters
        expected_length = len("dataset-") + 64
        assert len(hash_result) == expected_length

    def test_contains_returns_false_for_missing_content(self) -> None:
        """Test that contains returns False when content is not cached."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Cache(cache_path=Path(tmpdir))
            content = {"key": "value"}
            assert cache.contains(content) is False

    def test_contains_returns_true_after_adding(self) -> None:
        """Test that contains returns True after content is added to available hashes and dir has files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Cache(cache_path=Path(tmpdir))
            content = {"key": "value"}
            hash_val = Cache.get_hash(content)
            dataset_dir = cache.cache_path / hash_val
            dataset_dir.mkdir()
            (dataset_dir / "dummy.txt").touch()  # Create file
            cache.hashes.add(hash_val)
            assert cache.contains(content) is True

    def test_undo_cache_removes_directory(self) -> None:
        """Test that undo_cache removes the cache directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir)
            cache = Cache(cache_path=cache_path)
            assert cache_path.exists()
            cache.undo_cache()
            assert not cache_path.exists()

    def test_undo_cache_with_invalid_cache(self) -> None:
        """Test that undo_cache works correctly with invalid cache."""
        cache = Cache(cache_path=None)
        # Should not raise any exception
        cache.undo_cache()

    def test_remove_dataset(self) -> None:
        """Test removing a specific dataset from cache."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir)
            cache = Cache(cache_path=cache_path)

            # Create a mock dataset directory and add hash to available_hashes
            content = {"dataset_name": "test", "key": "value"}
            hash_val = Cache.get_hash(content)
            dataset_dir = cache_path / hash_val
            dataset_dir.mkdir(parents=True)
            (dataset_dir / "dummy.txt").touch()  # Ensure dir not empty
            cache.hashes.add(hash_val)

            assert dataset_dir.exists()
            cache.remove_dataset(content)
            assert not dataset_dir.exists()

    def test_remove_dataset_nonexistent(self) -> None:
        """Test removing a dataset that doesn't exist in cache."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Cache(cache_path=Path(tmpdir))
            content = {"dataset_name": "nonexistent"}
            # Should not raise any exception
            cache.remove_dataset(content)

    def test_get_cache_with_invalid_cache(self) -> None:
        """Test get_cache returns new dataset when cache is invalid."""
        cache = Cache(cache_path=None)
        mock_dataset_cls = MagicMock()
        content = {"key": "value"}

        cache.get_cache(content, mock_dataset_cls)
        mock_dataset_cls.assert_called_once_with(
            **content, augmentations=None, normalize=None
        )

    def test_get_cache_with_cached_data(self) -> None:
        """Test get_cache returns cached dataset when data exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir)
            cache = Cache(cache_path=cache_path)

            # Create a mock cached directory with content
            content = {"dataset_name": "test", "key": "value"}
            hash_val = Cache.get_hash(content)
            cached_dir = cache_path / hash_val
            cached_dir.mkdir(parents=True)
            (cached_dir / "test.txt").write_text("test")

            mock_dataset_cls = MagicMock()
            cache.get_cache(content, mock_dataset_cls)

            # Verify dataset was created with cached=True
            mock_dataset_cls.assert_called_once()
            call_kwargs = mock_dataset_cls.call_args[1]
            assert call_kwargs.get("cached") is True


class TestCacheIntegration:
    """Integration tests for Cache with real dataset operations."""

    def test_cache_hash_changes_with_content(self) -> None:
        """Test that cache hash changes when content parameters change."""
        base_content = {
            "base_path": "data/ultras",
            "dataset_name": "ultras",
            "transforms": [{"name": "resize", "args": {}}],
        }

        # Same content should produce same hash
        hash1 = Cache.get_hash(base_content)
        hash2 = Cache.get_hash(base_content)
        assert hash1 == hash2

        # Modified content should produce different hash
        modified_content = base_content.copy()
        modified_content["transforms"] = [
            {"name": "resize", "args": {"width": 100}}
        ]
        hash3 = Cache.get_hash(modified_content)
        assert hash1 != hash3
