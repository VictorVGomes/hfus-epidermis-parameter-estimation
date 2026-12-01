"""Unit tests for src/data/datasets/ultrassompele/datasingleton.py."""

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from src.data.datasets.ultrassompele.datasingleton import DataSingleton

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def png_image(tmp_path: Path) -> Path:
    """Write a small 3-channel PNG and return its path."""
    arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    p = tmp_path / "sample.png"
    Image.fromarray(arr).save(p)
    return p


# ---------------------------------------------------------------------------
# __init__
# ---------------------------------------------------------------------------


class TestDataSingletonInit:
    def test_valid_path_succeeds(self, png_image: Path):
        ds = DataSingleton(uid="P1_1", x=png_image)
        assert ds.uid == "P1_1"
        assert ds.x == png_image

    def test_transforms_stored(self, png_image: Path):
        transforms = [
            {
                "name": "resize",
                "init_args": {},
                "call_args": {"width": 32, "height": 32},
            }
        ]
        ds = DataSingleton(uid="P1_1", x=png_image, transforms=transforms)
        assert ds.transforms == transforms

    def test_missing_file_raises(self, tmp_path: Path):
        missing = tmp_path / "nonexistent.png"
        with pytest.raises(FileNotFoundError):
            DataSingleton(uid="P1_1", x=missing)

    def test_no_transforms_by_default(self, png_image: Path):
        ds = DataSingleton(uid="P1_1", x=png_image)
        assert ds.transforms is None


# ---------------------------------------------------------------------------
# get()
# ---------------------------------------------------------------------------


class TestDataSingletonGet:
    def test_returns_singleton_with_tensor(self, png_image: Path):
        ds = DataSingleton(uid="P1_1", x=png_image)
        result = ds.get()
        assert hasattr(result, "x")
        assert isinstance(result.x, torch.Tensor)

    def test_output_is_float_in_unit_range(self, png_image: Path):
        ds = DataSingleton(uid="P1_1", x=png_image)
        x = ds.get().x
        assert x.dtype == torch.float32
        assert x.min() >= 0.0
        assert x.max() <= 1.0

    def test_output_shape_is_chw(self, png_image: Path):
        ds = DataSingleton(uid="P1_1", x=png_image)
        x = ds.get().x
        # cv2 reads as HxWxC, permuted to CxHxW
        assert x.ndim == 3
        assert x.shape[0] == 3  # channels first

    def test_deterministic_across_calls(self, png_image: Path):
        ds = DataSingleton(uid="P1_1", x=png_image)
        x1 = ds.get().x
        x2 = ds.get().x
        assert torch.allclose(x1, x2)

    def test_resize_transform_applied(self, png_image: Path):
        transforms = [
            {
                "name": "resize",
                "init_args": {},
                "call_args": {"width": 32, "height": 32},
            }
        ]
        ds = DataSingleton(uid="P1_1", x=png_image, transforms=transforms)
        x = ds.get().x
        assert x.shape[1] == 32
        assert x.shape[2] == 32

    def test_no_transform_preserves_original_size(self, tmp_path: Path):
        arr = np.zeros((80, 100, 3), dtype=np.uint8)
        p = tmp_path / "rect.png"
        Image.fromarray(arr).save(p)
        ds = DataSingleton(uid="P1_1", x=p)
        x = ds.get().x
        assert x.shape[1] == 80
        assert x.shape[2] == 100


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------


class TestDataSingletonRepr:
    def test_contains_uid(self, png_image: Path):
        ds = DataSingleton(uid="P99_3", x=png_image)
        assert "P99_3" in repr(ds)

    def test_contains_uid_label(self, png_image: Path):
        ds = DataSingleton(uid="P1_1", x=png_image)
        assert "uid" in repr(ds)
