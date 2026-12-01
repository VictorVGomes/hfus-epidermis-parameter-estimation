"""Unit tests for src/data/datasets/ultrassompele/ultrassompele.py."""

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from src.data.datasets.ultrassompele.ultrassompele import UltrassompeleDataset

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_tif(path: Path, h: int = 32, w: int = 32) -> None:
    """Save a small RGB TIFF to *path*."""
    arr = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _make_dataset_dir(tmp_path: Path, count: int = 3) -> Path:
    """Create *count* TIFF images named P<i>_1.tif in *tmp_path*."""
    for i in range(1, count + 1):
        _write_tif(tmp_path / f"P{i}_1.tif")
    return tmp_path


# ---------------------------------------------------------------------------
# __post_init__ / basic construction
# ---------------------------------------------------------------------------


class TestUltrassompeleDatasetInit:
    def test_finds_all_images(self, tmp_path: Path):
        _make_dataset_dir(tmp_path, count=4)
        ds = UltrassompeleDataset(base_path=tmp_path)
        assert ds.n == 4

    def test_uids_sorted_by_patient_number(self, tmp_path: Path):
        # Create out-of-order names; dataset should sort by numeric patient id
        for i in [3, 1, 2]:
            _write_tif(tmp_path / f"P{i}_1.tif")
        ds = UltrassompeleDataset(base_path=tmp_path)
        assert ds.uids == ["P1_1", "P2_1", "P3_1"]

    def test_keep_ids_filters_dataset(self, tmp_path: Path):
        _make_dataset_dir(tmp_path, count=5)
        keep = {"P1_1", "P3_1"}
        ds = UltrassompeleDataset(base_path=tmp_path, keep_ids=keep)
        assert ds.n == 2
        assert set(ds.uids) == keep

    def test_empty_directory_gives_zero_samples(self, tmp_path: Path):
        ds = UltrassompeleDataset(base_path=tmp_path)
        assert ds.n == 0

    def test_singleton_files_populated(self, tmp_path: Path):
        _make_dataset_dir(tmp_path, count=3)
        ds = UltrassompeleDataset(base_path=tmp_path)
        assert len(ds.singleton_files) == 3

    def test_dataset_name_default(self, tmp_path: Path):
        ds = UltrassompeleDataset(base_path=tmp_path)
        assert ds.dataset_name == "ultrassompele"


# ---------------------------------------------------------------------------
# n property
# ---------------------------------------------------------------------------


class TestNProperty:
    def test_n_matches_len(self, tmp_path: Path):
        _make_dataset_dir(tmp_path, count=6)
        ds = UltrassompeleDataset(base_path=tmp_path)
        assert ds.n == len(ds.uids)

    def test_n_is_read_only_via_property(self, tmp_path: Path):
        ds = UltrassompeleDataset(base_path=tmp_path)
        # n is a property; attribute access must not raise
        _ = ds.n


# ---------------------------------------------------------------------------
# __getitem__
# ---------------------------------------------------------------------------


class TestGetItem:
    def test_returns_singleton_with_tensor(self, tmp_path: Path):
        _make_dataset_dir(tmp_path, count=2)
        ds = UltrassompeleDataset(base_path=tmp_path)
        item = ds[0]
        assert hasattr(item, "x")
        assert isinstance(item.x, torch.Tensor)

    def test_tensor_is_float_in_unit_range(self, tmp_path: Path):
        _make_dataset_dir(tmp_path, count=2)
        ds = UltrassompeleDataset(base_path=tmp_path)
        x = ds[0].x
        assert x.dtype == torch.float32
        assert x.min() >= 0.0
        assert x.max() <= 1.0

    def test_tensor_is_channels_first(self, tmp_path: Path):
        _make_dataset_dir(tmp_path, count=2)
        ds = UltrassompeleDataset(base_path=tmp_path)
        x = ds[0].x
        assert x.ndim == 3
        assert x.shape[0] == 3  # C, H, W

    def test_all_indices_accessible(self, tmp_path: Path):
        _make_dataset_dir(tmp_path, count=4)
        ds = UltrassompeleDataset(base_path=tmp_path)
        for i in range(ds.n):
            item = ds[i]
            assert item.x is not None

    def test_augmentation_applied(self, tmp_path: Path):
        """Normalisation augmentation should change pixel values."""
        _make_dataset_dir(tmp_path, count=2)
        augmentations = [
            {
                "name": "normalize",
                "init_args": {
                    "mean": [0.5, 0.5, 0.5],
                    "std": [0.5, 0.5, 0.5],
                },
            }
        ]
        ds_plain = UltrassompeleDataset(base_path=tmp_path)
        ds_norm = UltrassompeleDataset(
            base_path=tmp_path, augmentations=augmentations
        )
        x_plain = ds_plain[0].x
        x_norm = ds_norm[0].x
        # After (x - 0.5) / 0.5, values can be negative — plain values are [0,1]
        assert not torch.allclose(x_plain, x_norm)


# ---------------------------------------------------------------------------
# get_dataset_subset
# ---------------------------------------------------------------------------


class TestGetDatasetSubset:
    def test_subset_has_correct_size(self, tmp_path: Path):
        _make_dataset_dir(tmp_path, count=5)
        ds = UltrassompeleDataset(base_path=tmp_path)
        subset_ids = [ds.uids[0], ds.uids[2]]
        sub = ds.get_dataset_subset(subset_ids)
        assert sub.n == 2

    def test_subset_contains_requested_uids(self, tmp_path: Path):
        _make_dataset_dir(tmp_path, count=4)
        ds = UltrassompeleDataset(base_path=tmp_path)
        wanted = {ds.uids[0], ds.uids[1]}
        sub = ds.get_dataset_subset(list(wanted))
        assert set(sub.uids) == wanted

    def test_empty_intersection_raises(self, tmp_path: Path):
        _make_dataset_dir(tmp_path, count=3)
        ds = UltrassompeleDataset(base_path=tmp_path)
        with pytest.raises(ValueError, match="Subset not found"):
            ds.get_dataset_subset(["nonexistent_uid"])

    def test_returns_same_type(self, tmp_path: Path):
        _make_dataset_dir(tmp_path, count=3)
        ds = UltrassompeleDataset(base_path=tmp_path)
        sub = ds.get_dataset_subset([ds.uids[0]])
        assert isinstance(sub, UltrassompeleDataset)
