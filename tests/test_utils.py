"""Unit tests for src/utils.py."""

from pathlib import Path
from unittest.mock import Mock, patch

from omegaconf import DictConfig
import pytest

from src.utils import (
    get_callbacks,
    save_validation_results,
    set_overall_configuration,
)


@pytest.fixture
def mock_callback_conf():
    cfg = Mock(spec=DictConfig)
    cfg.items.return_value = [("ModelCheckpoint", {})]
    return cfg


@pytest.fixture
def mock_dirpath():
    return Path("/tmp/mock")


class TestGetCallbacks:
    def test_modelcheckpoint_dirpath(self, mock_callback_conf, mock_dirpath):
        callbacks_list = get_callbacks(mock_callback_conf, mock_dirpath)
        assert len(callbacks_list) > 0
        # First should be ModelCheckpoint with dirpath
        assert str(mock_dirpath) in str(callbacks_list[0].dirpath)

    def test_custom_callbacks(self):
        # Test if CUSTOM_CALLBACKS dict is used (empty now)
        pass  # Verify in integration

    def test_invalid_callback_raises(self, mock_callback_conf, mock_dirpath):
        mock_callback_conf.items.return_value = [("InvalidCallback", {})]
        with pytest.raises(AttributeError):
            get_callbacks(mock_callback_conf, mock_dirpath)


class TestSetOverallConfiguration:
    @pytest.fixture
    def mock_conf(self):
        cfg = Mock(spec=DictConfig)
        cfg.seed = 42
        cfg.precision = "high"
        return cfg

    @patch("src.utils.L.seed_everything")
    @patch("src.utils.set_float32_matmul_precision")
    @patch("src.utils.logger")
    def test_set_config(self, mock_logger, mock_matmul, mock_seed, mock_conf):
        set_overall_configuration(mock_conf)
        mock_seed.assert_called_once_with(42)
        mock_matmul.assert_called_once_with("high")
        mock_logger.info.assert_called()


class TestSaveValidationResults:
    def test_save_single_result(self, tmp_path: Path):
        results = [{"val_loss": 0.1, "val_iou": 0.8}]
        savepath = tmp_path / "results"
        save_validation_results(results, savepath)

        json_files = list(savepath.glob("*.json"))
        assert len(json_files) == 1
        assert json_files[0].exists()

    def test_save_multiple_results(self, tmp_path: Path):
        results = [
            {"val_loss": 0.1},
            {"val_iou": 0.8},
        ]
        savepath = tmp_path / "results"
        save_validation_results(results, savepath)
        json_files = list(savepath.glob("*.json"))
        assert len(json_files) == 2
