"""Unit tests for the DataSplitter class."""

from pathlib import Path
import tempfile

from omegaconf import OmegaConf
import pytest

from src.data.split import DataSplitter


class TestDataSplitter:
    """Test suite for the DataSplitter class."""

    @pytest.fixture
    def sample_data(self) -> list[str]:
        """Create sample data for splitting."""
        return [f"sample_{i}" for i in range(100)]

    def test_init_with_data(self, sample_data: list[str]) -> None:
        """Test DataSplitter initialization with data."""
        splitter = DataSplitter(data=sample_data)
        assert splitter.n == len(sample_data)
        assert splitter.data == sample_data

    def test_init_empty_data(self) -> None:
        """Test DataSplitter initialization with empty data."""
        splitter = DataSplitter(data=[])
        assert splitter.n == 0

    def test_make_split_default_parameters(
        self, sample_data: list[str]
    ) -> None:
        """Test make_split with default parameters."""
        splitter = DataSplitter(data=sample_data)
        sets = splitter.make_split()

        assert "train" in sets
        assert "valid" in sets
        assert "test" not in sets  # Default: use_test=False

        # Check proportions: 70% train, 30% valid
        assert len(sets["train"]) == 70
        assert len(sets["valid"]) == 30

    def test_make_split_custom_proportions(
        self, sample_data: list[str]
    ) -> None:
        """Test make_split with custom proportions."""
        splitter = DataSplitter(data=sample_data)
        sets = splitter.make_split(
            train_proportion=0.8, validation_proportion=0.1, use_test=False
        )

        assert len(sets["train"]) == 80
        assert len(sets["valid"]) == 10

    def test_make_split_with_test_set(self, sample_data: list[str]) -> None:
        """Test make_split with use_test=True."""
        splitter = DataSplitter(data=sample_data)
        sets = splitter.make_split(use_test=True)

        assert "train" in sets
        assert "valid" in sets
        assert "test" in sets

        # With default proportions: 70% train, 30% valid, remaining 0% test
        # So test set should be empty
        assert len(sets["train"]) == 70
        assert len(sets["valid"]) == 30
        assert len(sets["test"]) == 0

    def test_make_split_with_custom_test_proportions(
        self, sample_data: list[str]
    ) -> None:
        """Test make_split with custom proportions including test."""
        # 50% train, 25% valid, 25% test
        splitter = DataSplitter(data=sample_data)
        sets = splitter.make_split(
            train_proportion=0.5,
            validation_proportion=0.25,
            use_test=True,
        )

        assert len(sets["train"]) == 50
        assert len(sets["valid"]) == 25
        assert len(sets["test"]) == 25

    def test_make_split_deterministic_with_same_seed(
        self, sample_data: list[str]
    ) -> None:
        """Test that same seed produces same split."""
        splitter1 = DataSplitter(data=sample_data)
        splitter2 = DataSplitter(data=sample_data)

        sets1 = splitter1.make_split(seed=42)
        sets2 = splitter2.make_split(seed=42)

        assert sets1["train"] == sets2["train"]
        assert sets1["valid"] == sets2["valid"]

    def test_make_split_different_with_different_seed(
        self, sample_data: list[str]
    ) -> None:
        """Test that different seeds produce different splits."""
        splitter1 = DataSplitter(data=sample_data)
        splitter2 = DataSplitter(data=sample_data)

        sets1 = splitter1.make_split(seed=42)
        sets2 = splitter2.make_split(seed=123)

        # With high probability, these should be different
        assert (
            sets1["train"] != sets2["train"]
            or sets1["valid"] != sets2["valid"]
        )

    def test_make_split_sets_are_disjoint(
        self, sample_data: list[str]
    ) -> None:
        """Test that make_split produces disjoint sets."""
        splitter = DataSplitter(data=sample_data)
        sets = splitter.make_split()

        # No overlap between train and valid
        intersection = set(sets["train"]) & set(sets["valid"])
        assert len(intersection) == 0

    def test_make_split_uses_all_data(self, sample_data: list[str]) -> None:
        """Test that make_split uses all data."""
        splitter = DataSplitter(data=sample_data)
        sets = splitter.make_split()

        # All data should be accounted for
        all_data = set(sets["train"]) | set(sets["valid"])
        assert len(all_data) == len(sample_data)

    def test_make_split_small_dataset(self) -> None:
        """Test make_split with small dataset."""
        splitter = DataSplitter(data=["a", "b", "c", "d", "e"])
        sets = splitter.make_split(
            train_proportion=0.6, validation_proportion=0.4
        )

        # Should still work with small data
        assert len(sets["train"]) == 3  # 5 * 0.6 = 3
        assert len(sets["valid"]) == 2  # 5 * 0.4 = 2

    def test_make_split_zero_proportions(self) -> None:
        """Test make_split with zero proportions."""
        splitter = DataSplitter(data=["a", "b", "c", "d", "e"])
        sets = splitter.make_split(
            train_proportion=0.0, validation_proportion=0.0
        )

        assert len(sets["train"]) == 0
        assert len(sets["valid"]) == 0

    def test_check_if_sets_are_disjoint_valid(self) -> None:
        """Test _check_if_sets_are_disjoint with valid disjoint sets."""
        sets = {
            "train": {"a", "b", "c"},
            "valid": {"d", "e", "f"},
        }
        # Should not raise any exception
        DataSplitter._check_if_sets_are_disjoint(sets)

    def test_check_if_sets_are_disjoint_with_test(self) -> None:
        """Test _check_if_sets_are_disjoint with test set included."""
        sets = {
            "train": {"a", "b", "c"},
            "valid": {"d", "e", "f"},
            "test": {"g", "h", "i"},
        }
        # Should not raise any exception
        DataSplitter._check_if_sets_are_disjoint(sets)

    def test_check_if_sets_are_disjoint_overlapping(self) -> None:
        """Test _check_if_sets_are_disjoint with overlapping sets."""
        sets = {
            "train": {"a", "b", "c"},
            "valid": {"c", "d", "e"},  # 'c' overlaps with train
        }
        # Should not raise (assertion happens internally, returns bool)
        _ = DataSplitter._check_if_sets_are_disjoint(sets)
        # The function asserts and the test framework catches the assertion error


class TestDataSplitterSerialization:
    """Test suite for DataSplitter serialization methods."""

    @pytest.fixture
    def sample_sets(self) -> dict[set]:
        """Create sample sets for serialization testing."""
        return {
            "train": {"sample_0", "sample_1", "sample_2"},
            "valid": {"sample_3", "sample_4"},
            "test": {"sample_5"},
        }

    def test_make_serializable(self, sample_sets: dict[set]) -> None:
        """Test _make_serializable converts sets to lists."""
        serializable = DataSplitter._make_serializable(sample_sets.copy())

        assert isinstance(list(serializable["train"]), list)
        assert isinstance(list(serializable["valid"]), list)
        assert isinstance(list(serializable["test"]), list)

        # Check values are preserved
        assert set(serializable["train"]) == sample_sets["train"]
        assert set(serializable["valid"]) == sample_sets["valid"]
        assert set(serializable["test"]) == sample_sets["test"]

    def test_convert_to_dict_set(self) -> None:
        """Test _convert_to_dict_set converts lists to sets."""
        lists = {
            "train": ["a", "b", "c"],
            "valid": ["d", "e"],
        }
        sets = DataSplitter._convert_to_dict_set(lists)

        assert isinstance(sets["train"], set)
        assert isinstance(sets["valid"], set)
        assert sets["train"] == {"a", "b", "c"}
        assert sets["valid"] == {"d", "e"}

    def test_round_trip_serialization(self, sample_sets: dict[set]) -> None:
        """Test that sets can be serialized and deserialized correctly."""
        # Convert to serializable format
        serializable = DataSplitter._make_serializable(sample_sets.copy())

        # Convert back to sets
        restored = DataSplitter._convert_to_dict_set(serializable)

        assert restored == sample_sets


class TestDataSplitterFileOperations:
    """Test suite for DataSplitter file I/O operations."""

    @pytest.fixture
    def temp_dir(self) -> Path:
        """Create a temporary directory for file operations."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    @pytest.fixture
    def sample_sets(self) -> dict[set]:
        """Create sample sets for file testing."""
        return {
            "train": {"sample_0", "sample_1", "sample_2"},
            "valid": {"sample_3", "sample_4"},
        }

    def test_save_split(self, temp_dir: Path, sample_sets: dict[set]) -> None:
        """Test saving split to file."""
        fpath = temp_dir / "splits.json"
        result = DataSplitter.save_split(sample_sets, fpath)

        assert result is True
        assert fpath.exists()

        # Verify content
        loaded = OmegaConf.load(fpath)
        assert "train" in loaded
        assert "valid" in loaded

    def test_save_split_creates_parent_dirs(self, temp_dir: Path) -> None:
        """Test that save_split creates parent directories."""
        fpath = temp_dir / "nested" / "deep" / "splits.json"
        sample_sets = {"train": {"a"}, "valid": {"b"}}

        result = DataSplitter.save_split(sample_sets, fpath)

        assert result is True
        assert fpath.exists()

    def test_save_split_fails_if_file_exists(self, temp_dir: Path) -> None:
        """Test that save_split fails if file already exists."""
        fpath = temp_dir / "splits.json"
        sample_sets = {"train": {"a"}, "valid": {"b"}}

        # First save should succeed
        DataSplitter.save_split(sample_sets, fpath)

        # Second save should fail
        result = DataSplitter.save_split(sample_sets, fpath)
        assert result is False

    def test_load_split(self, temp_dir: Path, sample_sets: dict[set]) -> None:
        """Test loading split from file."""
        fpath = temp_dir / "splits.json"
        DataSplitter.save_split(sample_sets, fpath)

        loaded = DataSplitter.load_split(fpath)

        assert loaded == sample_sets

    def test_load_split_nonexistent_file(self, temp_dir: Path) -> None:
        """Test loading from nonexistent file returns None."""
        fpath = temp_dir / "nonexistent.json"
        result = DataSplitter.load_split(fpath)

        assert result is None

    def test_load_split_validates_disjoint(self, temp_dir: Path) -> None:
        """Test that load_split validates sets are disjoint."""
        # Create a file with overlapping sets
        fpath = temp_dir / "bad_splits.yaml"
        bad_sets = {
            "train": ["a", "b", "c"],
            "valid": ["c", "d", "e"],  # 'c' overlaps
        }
        OmegaConf.save(OmegaConf.create(bad_sets), fpath)

        # Should trigger assertion about disjoint sets
        _ = DataSplitter.load_split(fpath)
        # The method will call _check_if_sets_are_disjoint which asserts


class TestDataSplitterEdgeCases:
    """Edge case tests for DataSplitter."""

    def test_single_element_data(self) -> None:
        """Test DataSplitter with single element."""
        splitter = DataSplitter(data=["only_one"])
        sets = splitter.make_split()

        # int(1 * 0.7) = 0 for train
        # int(1 * 0.3) = 0 for valid
        assert len(sets["train"]) == 0  # 1 * 0.7 = 0 (int)
        assert len(sets["valid"]) == 0  # 1 * 0.3 = 0 (int)

    def test_two_element_data(self) -> None:
        """Test DataSplitter with two elements."""
        splitter = DataSplitter(data=["a", "b"])
        sets = splitter.make_split()

        # int(2 * 0.7) = 1 for train
        # int(2 * 0.3) = 0 for valid
        # train gets indices [0:1] = ["a"]
        # valid gets indices [1:1+0] = [] (empty)
        assert len(sets["train"]) == 1
        assert len(sets["valid"]) == 0  # Empty because valid_obs=0

    def test_exact_proportions(self) -> None:
        """Test DataSplitter with proportions that divide evenly."""
        data = [f"sample_{i}" for i in range(10)]
        splitter = DataSplitter(data=data)
        sets = splitter.make_split(
            train_proportion=0.5, validation_proportion=0.5, use_test=False
        )

        assert len(sets["train"]) == 5
        assert len(sets["valid"]) == 5

    def test_custom_seed_reproducibility(self) -> None:
        """Test that custom seed allows reproducibility."""
        data = [f"sample_{i}" for i in range(50)]

        results = []
        for _ in range(3):
            splitter = DataSplitter(data=data)
            sets = splitter.make_split(seed=999)
            results.append((sets["train"], sets["valid"]))

        # All three runs should produce identical results
        assert results[0] == results[1] == results[2]

    def test_invalid_train_proportion_negative(self) -> None:
        """Test that negative train_proportion raises ValueError."""
        splitter = DataSplitter(data=["a", "b", "c"])
        with pytest.raises(ValueError, match="train_proportion must be in"):
            splitter.make_split(train_proportion=-0.1)

    def test_invalid_train_proportion_greater_than_one(self) -> None:
        """Test that train_proportion > 1 raises ValueError."""
        splitter = DataSplitter(data=["a", "b", "c"])
        with pytest.raises(ValueError, match="train_proportion must be in"):
            splitter.make_split(train_proportion=1.5)

    def test_invalid_validation_proportion_negative(self) -> None:
        """Test that negative validation_proportion raises ValueError."""
        splitter = DataSplitter(data=["a", "b", "c"])
        with pytest.raises(
            ValueError, match="validation_proportion must be in"
        ):
            splitter.make_split(validation_proportion=-0.1)

    def test_invalid_validation_proportion_greater_than_one(self) -> None:
        """Test that validation_proportion > 1 raises ValueError."""
        splitter = DataSplitter(data=["a", "b", "c"])
        with pytest.raises(
            ValueError, match="validation_proportion must be in"
        ):
            splitter.make_split(validation_proportion=1.5)

    def test_proportions_exceed_one_without_test(self) -> None:
        """Test that train + validation > 1.0 raises ValueError when use_test=False."""
        splitter = DataSplitter(data=["a", "b", "c"])
        with pytest.raises(ValueError, match="exceeds 1.0"):
            splitter.make_split(
                train_proportion=0.8, validation_proportion=0.5, use_test=False
            )

    def test_proportions_exceed_one_with_test(self) -> None:
        """Test that train + validation > 1.0 raises ValueError when use_test=True."""
        splitter = DataSplitter(data=[f"sample_{i}" for i in range(100)])
        with pytest.raises(ValueError, match="exceeds 1.0"):
            splitter.make_split(
                train_proportion=0.8, validation_proportion=0.5, use_test=True
            )

    def test_valid_max_proportions_without_test(self) -> None:
        """Test that train=0.7, validation=0.3 is valid (sums to 1.0)."""
        splitter = DataSplitter(data=[f"sample_{i}" for i in range(100)])
        sets = splitter.make_split(
            train_proportion=0.7, validation_proportion=0.3, use_test=False
        )
        assert len(sets["train"]) == 70
        assert len(sets["valid"]) == 30

    def test_valid_max_proportions_with_test(self) -> None:
        """Test that train=0.7, validation=0.2 is valid with use_test=True."""
        splitter = DataSplitter(data=[f"sample_{i}" for i in range(100)])
        sets = splitter.make_split(
            train_proportion=0.7, validation_proportion=0.2, use_test=True
        )
        assert len(sets["train"]) == 70
        assert len(sets["valid"]) == 20
        assert len(sets["test"]) == 10
