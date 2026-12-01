"""Unit tests for src/data/lightning_dataloader.py."""

from collections import namedtuple
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from torch import Tensor

from src.data.lightning_dataloader import (
    SkinDataModule,
    UltrassompeleDataModule,
    WrappedDataset,
    _silence_opencv_workers,
    _UltrassompeleDataset,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_base_dataset(n: int = 4):
    """Return a MagicMock that behaves like a BaseDataset."""
    ds = MagicMock()
    ds.n = n
    ds.__getitem__ = MagicMock(
        side_effect=lambda idx: (torch.zeros(3, 8, 8), torch.zeros(1, 8, 8))
    )
    return ds


def _make_mock_loader(n: int = 4):
    """Return a MagicMock that behaves like a CustomDataLoader dict."""
    mock_ds = _make_mock_base_dataset(n)
    loader = MagicMock()
    loader.__getitem__ = MagicMock(return_value=mock_ds)
    return loader


def _make_tif_dir(tmp_path, count: int = 2):
    """Create *count* minimal TIFF images named P<i>_1.tif."""
    from PIL import Image

    for i in range(1, count + 1):
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[:, :, 0] = i * 40  # non-uniform so cv2 doesn't return None
        Image.fromarray(arr).save(tmp_path / f"P{i}_1.tif")
    return tmp_path


# ---------------------------------------------------------------------------
# Dataset (BaseDataset wrapper)
# ---------------------------------------------------------------------------


class TestDatasetWrapper:
    """Tests for the WrappedDataset wrapper class."""

    def test_len_delegates_to_n(self):
        ds = _make_mock_base_dataset(n=7)
        wrapper = WrappedDataset(ds)
        assert len(wrapper) == 7

    def test_getitem_returns_tensor_tuple(self):
        ds = _make_mock_base_dataset(n=3)
        wrapper = WrappedDataset(ds)
        x, y = wrapper[0]
        assert isinstance(x, Tensor)
        assert isinstance(y, Tensor)

    def test_getitem_delegates_index(self):
        ds = _make_mock_base_dataset(n=3)
        wrapper = WrappedDataset(ds)
        wrapper[2]
        ds.__getitem__.assert_called_with(2)


# ---------------------------------------------------------------------------
# _silence_opencv_workers
# ---------------------------------------------------------------------------


class TestSilenceOpencvWorkers:
    """Tests for the DataLoader worker init function."""

    def test_does_not_raise_for_worker_zero(self):
        _silence_opencv_workers(0)  # must not raise

    def test_accepts_any_worker_id(self):
        _silence_opencv_workers(99)  # must not raise

    def test_suppresses_cv2_attribute_error(self):
        """If cv2.setLogLevel is unavailable, function must still return cleanly."""
        with patch(
            "builtins.__import__",
            side_effect=lambda name, *a, **kw: (
                __import__(name, *a, **kw)
                if name != "cv2"
                else MagicMock(
                    setLogLevel=MagicMock(side_effect=AttributeError)
                )
            ),
        ):
            # Even in a fresh-import context the function should not propagate
            _silence_opencv_workers(0)


# ---------------------------------------------------------------------------
# SkinDataModule
# ---------------------------------------------------------------------------


class TestSkinDataModule:
    """Tests for SkinDataModule."""

    def test_init_stores_hyperparams(self):
        dm = SkinDataModule(
            dataloader=_make_mock_loader(), batch_size=16, num_workers=2
        )
        assert dm.batch_size == 16
        assert dm.num_workers == 2

    def test_setup_creates_train_and_valid_datasets(self):
        dm = SkinDataModule(dataloader=_make_mock_loader())
        dm.setup()
        assert isinstance(dm.train, WrappedDataset)
        assert isinstance(dm.valid, WrappedDataset)

    def test_setup_passes_correct_split_keys(self):
        loader = _make_mock_loader()
        dm = SkinDataModule(dataloader=loader)
        dm.setup()
        calls = [c.args[0] for c in loader.__getitem__.call_args_list]
        assert "train" in calls
        assert "valid" in calls

    @patch("src.data.lightning_dataloader.DataLoader")
    def test_train_dataloader_returns_dataloader(self, mock_dl):
        mock_dl.return_value = MagicMock()
        dm = SkinDataModule(
            dataloader=_make_mock_loader(), batch_size=4, num_workers=0
        )
        dm.setup()
        result = dm.train_dataloader()
        mock_dl.assert_called()
        assert result is mock_dl.return_value

    @patch("src.data.lightning_dataloader.DataLoader")
    def test_val_dataloader_returns_dataloader(self, mock_dl):
        mock_dl.return_value = MagicMock()
        dm = SkinDataModule(
            dataloader=_make_mock_loader(), batch_size=4, num_workers=0
        )
        dm.setup()
        result = dm.val_dataloader()
        mock_dl.assert_called()
        assert result is mock_dl.return_value

    @patch("src.data.lightning_dataloader.DataLoader")
    def test_predict_dataloader_returns_dataloader(self, mock_dl):
        mock_dl.return_value = MagicMock()
        dm = SkinDataModule(
            dataloader=_make_mock_loader(), batch_size=4, num_workers=0
        )
        dm.setup()
        result = dm.predict_dataloader()
        mock_dl.assert_called()
        assert result is mock_dl.return_value

    def test_test_dataloader_returns_none(self):
        dm = SkinDataModule(dataloader=_make_mock_loader())
        assert dm.test_dataloader() is None

    def test_teardown_does_not_raise(self):
        dm = SkinDataModule(dataloader=_make_mock_loader())
        dm.teardown()  # must be a no-op


# ---------------------------------------------------------------------------
# _UltrassompeleDataset
# ---------------------------------------------------------------------------

Singleton = namedtuple("Singleton", ["x"])


class TestUltrassompeleDatasetWrapper:
    """Tests for the _UltrassompeleDataset (x + uid) wrapper."""

    def _make_raw(self, n: int = 3):
        raw = MagicMock()
        raw.n = n
        raw.uids = [f"P{i}_1" for i in range(1, n + 1)]
        raw.__getitem__ = MagicMock(
            side_effect=lambda idx: Singleton(torch.zeros(3, 8, 8))
        )
        return raw

    def test_len(self):
        raw = self._make_raw(n=5)
        ds = _UltrassompeleDataset(raw)
        assert len(ds) == 5

    def test_getitem_returns_tensor_and_string(self):
        raw = self._make_raw(n=2)
        ds = _UltrassompeleDataset(raw)
        x, uid = ds[0]
        assert isinstance(x, Tensor)
        assert isinstance(uid, str)

    def test_uid_matches_position(self):
        raw = self._make_raw(n=3)
        ds = _UltrassompeleDataset(raw)
        _, uid = ds[1]
        assert uid == raw.uids[1]

    def test_x_comes_from_singleton(self):
        sentinel = torch.full((3, 8, 8), 0.42)
        raw = MagicMock()
        raw.n = 1
        raw.uids = ["P1_1"]
        raw.__getitem__ = MagicMock(return_value=Singleton(sentinel))
        ds = _UltrassompeleDataset(raw)
        x, _ = ds[0]
        assert torch.allclose(x, sentinel)


# ---------------------------------------------------------------------------
# UltrassompeleDataModule
# ---------------------------------------------------------------------------


class TestUltrassompeleDataModule:
    """Tests for UltrassompeleDataModule."""

    def test_setup_creates_dataset_attribute(self, tmp_path):
        _make_tif_dir(tmp_path, count=2)
        dm = UltrassompeleDataModule(
            base_path=str(tmp_path),
            transforms=[],
            augmentations=[],
            batch_size=2,
            num_workers=0,
        )
        dm.setup()
        assert hasattr(dm, "dataset")
        assert isinstance(dm.dataset, _UltrassompeleDataset)

    def test_setup_exposes_uids(self, tmp_path):
        _make_tif_dir(tmp_path, count=3)
        dm = UltrassompeleDataModule(
            base_path=str(tmp_path),
            transforms=[],
            augmentations=[],
        )
        dm.setup()
        assert len(dm.uids) == 3

    def test_uids_match_filenames(self, tmp_path):
        _make_tif_dir(tmp_path, count=2)
        dm = UltrassompeleDataModule(
            base_path=str(tmp_path),
            transforms=[],
            augmentations=[],
        )
        dm.setup()
        assert set(dm.uids) == {"P1_1", "P2_1"}

    @patch("src.data.lightning_dataloader.DataLoader")
    def test_predict_dataloader_passes_worker_init(self, mock_dl, tmp_path):
        mock_dl.return_value = MagicMock()
        _make_tif_dir(tmp_path, count=2)
        dm = UltrassompeleDataModule(
            base_path=str(tmp_path),
            transforms=[],
            augmentations=[],
            batch_size=2,
            num_workers=0,
        )
        dm.setup()
        dm.predict_dataloader()
        _, kwargs = mock_dl.call_args
        assert "worker_init_fn" in kwargs
        assert kwargs["worker_init_fn"] is _silence_opencv_workers

    @patch("src.data.lightning_dataloader.DataLoader")
    def test_predict_dataloader_returns_dataloader(self, mock_dl, tmp_path):
        mock_dl.return_value = MagicMock()
        _make_tif_dir(tmp_path, count=2)
        dm = UltrassompeleDataModule(
            base_path=str(tmp_path),
            transforms=[],
            augmentations=[],
        )
        dm.setup()
        result = dm.predict_dataloader()
        assert result is mock_dl.return_value
