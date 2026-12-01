"""Unit tests for src/models/lightning_model.py."""

from unittest.mock import MagicMock, patch

from omegaconf import DictConfig
import pytest
import torch

from src.models.lightning_model import LightningModel


@pytest.fixture
def mock_cfg():
    cfg = MagicMock(spec=DictConfig)
    cfg.model = MagicMock()
    cfg.model.name = "dinov3"
    cfg.model.params = MagicMock()
    cfg.model.params.n_classes = 2
    cfg.loss_function = MagicMock()
    cfg.loss_function.name = "dice"
    cfg.loss_function.kwargs = {}
    cfg.optimizer = MagicMock()
    cfg.scheduler = MagicMock()
    return cfg


class TestLightningModelInit:
    @patch("src.models.lightning_model.get_model")
    @patch("src.models.lightning_model.get_loss_fn")
    def test_init(self, mock_loss, mock_model, mock_cfg):
        mock_model.return_value = MagicMock()
        mock_loss.return_value = MagicMock()
        model = LightningModel(mock_cfg)
        mock_model.assert_called_once_with(mock_cfg.model)
        mock_loss.assert_called_once()
        assert hasattr(model, "model")
        assert hasattr(model, "criterion")
        assert model.cfg == mock_cfg

    @patch("src.models.lightning_model.get_model")
    def test_model_init_weights(self, mock_model, mock_cfg):
        mock_model_instance = MagicMock()
        mock_model_instance.init_weights = MagicMock()
        mock_model.return_value = mock_model_instance
        LightningModel(mock_cfg)
        mock_model_instance.init_weights.assert_called_once()


class TestLightningModelForward:
    @patch("src.models.lightning_model.get_model")
    def test_forward_shape(self, mock_get_model, mock_cfg):
        model = LightningModel(mock_cfg)
        model.model = MagicMock()
        model.model.return_value = torch.rand(1, 2, 64, 64)
        x = torch.rand(1, 3, 64, 64)
        out = model(x)
        model.model.assert_called_once_with(x)
        assert out.shape == (1, 2, 64, 64)


class TestCommonStep:
    @patch("src.models.lightning_model.get_model")
    @patch("src.models.lightning_model.get_loss_fn")
    def test_common_step(self, mock_get_loss_fn, mock_get_model, mock_cfg):
        model = LightningModel(mock_cfg)
        model.model = MagicMock()
        model.model.auxiliary_loss = None
        model.criterion = MagicMock()
        model.model.return_value = torch.rand(1, 2, 64, 64)
        model.criterion.return_value = 0.5
        batch = (torch.rand(1, 3, 64, 64), torch.rand(1, 1, 64, 64))
        y, preds, loss = model._common_step(batch)
        assert preds.shape == (1, 64, 64)
        assert y.shape == (1, 64, 64)
        assert loss == 0.5


class TestTrainingStep:
    @patch("src.models.lightning_model.get_model")
    def test_training_step(self, mock_get_model, mock_cfg):
        model = LightningModel(mock_cfg)
        model._common_step = MagicMock(
            return_value=(torch.zeros(64, 64), torch.zeros(64, 64), 0.3)
        )
        model.train_loss.update = MagicMock()
        model.train_accuracy.update = MagicMock()
        model.train_f1.update = MagicMock()
        model.train_iou.update = MagicMock()
        model.log = MagicMock()
        batch = (None, None)
        loss = model.training_step(batch, 0)
        assert loss == 0.3
        model.train_loss.update.assert_called()
        model.log.assert_called()


class TestConfigureOptimizers:
    @patch("src.models.lightning_model.get_model")
    @patch("src.models.lightning_model.get_optimizer")
    @patch("src.models.lightning_model.get_lr_scheduler")
    def test_configure_optimizers(
        self, mock_scheduler, mock_optimizer, mock_get_model, mock_cfg
    ):
        mock_opt_class = MagicMock()
        mock_optimizer.return_value = mock_opt_class
        mock_opt_instance = MagicMock()
        mock_opt_class.return_value = mock_opt_instance
        mock_sch_instance = MagicMock()
        mock_scheduler.return_value = mock_sch_instance

        model = LightningModel(mock_cfg)
        optim_config = model.configure_optimizers()

        assert "optimizer" in optim_config
        assert "lr_scheduler" in optim_config
        mock_optimizer.assert_called()
        mock_scheduler.return_value.assert_called_once_with(mock_opt_instance)


class TestEpochEnds:
    @patch("src.models.lightning_model.get_model")
    def test_on_train_epoch_end(self, mock_get_model, mock_cfg):
        model = LightningModel(mock_cfg)
        model.train_loss.compute = MagicMock(return_value=0.2)
        model.train_accuracy.compute = MagicMock(return_value=0.8)
        model.train_f1.compute = MagicMock(return_value=0.8)
        model.train_iou.compute = MagicMock(return_value=0.8)
        model.train_loss.reset = MagicMock()
        model.log = MagicMock()
        model.on_train_epoch_end()
        model.log.assert_any_call(
            "train/loss", 0.2, on_step=False, on_epoch=True, prog_bar=True
        )
        model.train_loss.reset.assert_called()

    @patch("src.models.lightning_model.get_model")
    def test_on_validation_epoch_end(self, mock_get_model, mock_cfg):
        # Similar assertions
        model = LightningModel(mock_cfg)
        model.val_loss.compute = MagicMock(return_value=0.1)
        model.val_accuracy.compute = MagicMock(return_value=0.8)
        model.val_f1.compute = MagicMock(return_value=0.8)
        model.val_iou.compute = MagicMock(return_value=torch.tensor(0.8))
        model.val_per_class_f1.compute = MagicMock(
            return_value=torch.tensor([0.9, 0.7])
        )
        model.log = MagicMock()
        model.on_validation_epoch_end()
        model.log.assert_called()


class TestPredictStep:
    @patch("src.models.lightning_model.get_model")
    def test_predict_step(self, mock_get_model, mock_cfg):
        model = LightningModel(mock_cfg)
        model.forward = MagicMock(return_value=torch.rand(1, 2, 64, 64))
        batch = (torch.rand(1, 3, 64, 64), torch.rand(1, 1, 64, 64))
        result = model.predict_step(batch, 0)
        assert "preds" in result
        assert "y" in result
        assert "logits" in result
