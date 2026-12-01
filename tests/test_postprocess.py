"""Unit tests for src/segmentation/postprocess.py."""

from unittest.mock import MagicMock, patch

import numpy as np
from omegaconf import DictConfig, OmegaConf
import pytest
import torch

import src.models.postprocessing as postprocessors
from src.segmentation.postprocess import (
    _colorize_mask,
    _denorm_image,
    _find_training_config,
    apply_pipeline,
    apply_postprocessing,
    build_pipeline,
    compute_metrics,
    get_postprocessor,
    main,
    run_full_postprocessing,
    run_tta_inference,
    save_comparison_images,
)


@pytest.fixture
def mock_cfg():
    cfg = MagicMock(spec=DictConfig)
    cfg.postprocessing = MagicMock()
    cfg.postprocessing.checkpoint = "mock.ckpt"
    return cfg


class TestGetPostprocessor:
    @patch("src.segmentation.postprocess.postprocessors")
    def test_gets_postprocessor(self, mock_postprocessors):
        cfg = MagicMock()
        cfg.method.name = "ConnectedComponentAnalysis"
        cfg.method.init = {"param": 1}
        mock_method = MagicMock()
        mock_postprocessors.ConnectedComponentAnalysis.return_value = (
            mock_method
        )
        processor = get_postprocessor(cfg)
        mock_postprocessors.ConnectedComponentAnalysis.assert_called_once_with(
            **cfg.method.init
        )
        assert processor == mock_method


def test_no_postprocessor():
    cfg = MagicMock()
    cfg.method = None
    assert get_postprocessor(cfg) is None


@pytest.mark.parametrize("n_classes", [2, 3])
def test_compute_metrics(n_classes):
    preds = torch.tensor([[0, 1], [1, 0]])
    targets = torch.tensor([[0, 0], [1, 1]])
    metrics = compute_metrics(preds, targets, n_classes)
    assert "accuracy" in metrics
    assert "f1" in metrics
    assert "iou" in metrics
    for c in range(n_classes):
        assert f"dice_class_{c}" in metrics


class TestApplyPostprocessing:
    def test_basic_apply(self):
        preds = torch.tensor([[[0]], [[1]]])  # B,H,W
        postprocessor = MagicMock()
        postprocessor.apply.return_value = torch.ones(
            (2, 2, 1, 1), dtype=torch.float32
        )
        processed = apply_postprocessing(preds, postprocessor, 2, "cpu")
        assert processed.shape == (2, 1, 1)


class TestMedianFiltering:
    def test_output_shape_unchanged(self):
        mf = postprocessors.MedianFiltering(kernel_size=3)
        preds = torch.rand(2, 3, 64, 64)
        out = mf.apply(preds)
        assert out.shape == preds.shape

    def test_even_kernel_raises(self):
        with pytest.raises(ValueError):
            postprocessors.MedianFiltering(kernel_size=4)

    def test_repr(self):
        assert "MedianFiltering" in repr(postprocessors.MedianFiltering(3))


class TestConvexHullPostprocessing:
    def test_output_shape_unchanged(self):
        ch = postprocessors.ConvexHullPostprocessing()
        mask = torch.zeros(1, 3, 64, 64)
        mask[0, 1, 20:40, 20:40] = 1.0
        out = ch.apply(mask)
        assert out.shape == mask.shape

    def test_background_unchanged(self):
        ch = postprocessors.ConvexHullPostprocessing(skip_background=True)
        mask = torch.zeros(1, 3, 64, 64)
        mask[0, 0, 10:20, 10:20] = 1.0  # background
        out = ch.apply(mask)
        assert torch.allclose(out[0, 0], mask[0, 0])

    def test_repr(self):
        assert "ConvexHullPostprocessing" in repr(
            postprocessors.ConvexHullPostprocessing()
        )


class TestPostprocessMain:
    @patch("src.segmentation.postprocess.save_validation_results")
    @patch("src.segmentation.postprocess.compute_metrics")
    @patch("src.segmentation.postprocess.get_callbacks")
    @patch("src.segmentation.postprocess.get_postprocessor")
    @patch("src.segmentation.postprocess.SkinDataModule")
    @patch("src.segmentation.postprocess.DataLoader")
    @patch("src.segmentation.postprocess.OmegaConf.select")
    @patch("src.segmentation.postprocess.OmegaConf.load")
    @patch("src.segmentation.postprocess.set_overall_configuration")
    @patch("src.segmentation.postprocess.L.Trainer")
    @patch("src.segmentation.postprocess.LightningModel.load_from_checkpoint")
    @patch("hydra.core.hydra_config.HydraConfig.get")
    def test_main_flow(
        self,
        mock_hydra_config,
        mock_load_model,
        mock_trainer,
        mock_set_config,
        mock_omegaconf_load,
        mock_omegaconf_select,
        mock_data_loader,
        mock_skin_datamodule,
        mock_get_postprocessor,
        mock_get_callbacks,
        mock_compute_metrics,
        mock_save_results,
    ):
        mock_cfg = MagicMock()
        mock_cfg.postprocessing.checkpoint = "mock.ckpt"
        mock_cfg.postprocessing.output_dir = "/tmp/mock_output"

        mock_omegaconf_select.return_value = "/tmp/mock_training_config.yaml"

        mock_conf = MagicMock()
        mock_conf.training.trainer = {}
        mock_conf.data.cache = {}
        mock_conf.data.lightning_datamodule = {}
        mock_omegaconf_load.return_value = mock_conf

        mock_hydra_config.return_value = MagicMock(
            runtime=MagicMock(output_dir="/tmp/mock")
        )

        mock_model = MagicMock()
        mock_load_model.return_value = mock_model

        mock_trainer_instance = MagicMock()
        mock_trainer.return_value = mock_trainer_instance
        mock_trainer_instance.predict.return_value = [
            {
                "preds": torch.zeros(1),
                "y": torch.zeros(1),
                "logits": torch.zeros(1),
            }
        ]

        mock_get_postprocessor.return_value = None
        mock_compute_metrics.return_value = {
            "accuracy": 0.9,
            "f1": 0.8,
            "iou": 0.7,
        }

        main(mock_cfg)

        mock_load_model.assert_called()
        mock_trainer.assert_called()
        mock_compute_metrics.assert_called()
        mock_save_results.assert_called()


# ---------------------------------------------------------------------------
# build_pipeline / apply_pipeline
# ---------------------------------------------------------------------------


class TestBuildPipeline:
    def test_single_step(self):
        cfg = OmegaConf.create([{"name": "HoleFilling", "init": {}}])
        pipeline = build_pipeline(cfg)
        assert len(pipeline) == 1
        assert isinstance(pipeline[0], postprocessors.HoleFilling)

    def test_multi_step(self):
        cfg = OmegaConf.create(
            [
                {"name": "HoleFilling", "init": {}},
                {"name": "MedianFiltering", "init": {"kernel_size": 3}},
            ]
        )
        pipeline = build_pipeline(cfg)
        assert len(pipeline) == 2

    def test_empty_pipeline(self):
        assert build_pipeline([]) == []


class TestApplyPipeline:
    def test_empty_pipeline_returns_unchanged(self):
        preds = torch.zeros(2, 8, 8, dtype=torch.long)
        out = apply_pipeline(preds, [], n_classes=3, device="cpu")
        assert torch.equal(out, preds)

    def test_pipeline_output_shape(self):
        preds = torch.randint(0, 3, (2, 32, 32))
        cfg = OmegaConf.create(
            [
                {"name": "HoleFilling", "init": {}},
            ]
        )
        pipeline = build_pipeline(cfg)
        out = apply_pipeline(preds, pipeline, n_classes=3, device="cpu")
        assert out.shape == preds.shape

    def test_pipeline_values_in_range(self):
        preds = torch.randint(0, 3, (1, 32, 32))
        cfg = OmegaConf.create([{"name": "HoleFilling", "init": {}}])
        pipeline = build_pipeline(cfg)
        out = apply_pipeline(preds, pipeline, n_classes=3, device="cpu")
        assert out.min() >= 0
        assert out.max() < 3

    def test_hole_filling_does_not_blacken_foreground(self):
        """HoleFilling on background channel must not overwrite foreground classes.

        Regression test: binary_fill_holes on channel 0 fills the foreground
        interior (a "hole" in the background), making channel 0 = 1 everywhere.
        Without the background-suppression fix, argmax always returns 0 (black).
        """
        # 32×32 image: outer ring = background (0), inner 16×16 block = class 1
        preds = torch.zeros(1, 32, 32, dtype=torch.long)
        preds[0, 8:24, 8:24] = 1

        pipeline = build_pipeline(
            OmegaConf.create([{"name": "HoleFilling", "init": {}}])
        )
        out = apply_pipeline(preds, pipeline, n_classes=3, device="cpu")

        # The foreground block must survive hole-filling
        assert (out[0, 8:24, 8:24] == 1).all(), (
            "foreground was erased (black image bug)"
        )
        assert (out[0, 0:8, :] == 0).all(), (
            "background border should remain background"
        )


# ---------------------------------------------------------------------------
# TTA
# ---------------------------------------------------------------------------


class TestRunTTAInference:
    def test_output_shapes(self):
        B, C, H, W = 2, 3, 16, 16
        n_classes = 3

        model = MagicMock()
        model.eval = MagicMock()
        model.parameters = MagicMock(return_value=iter([torch.zeros(1)]))
        # Return random logits for every forward call
        model.side_effect = lambda x: torch.randn(x.shape[0], n_classes, H, W)
        model.__call__ = model.side_effect

        datamodule = MagicMock()
        batch_x = torch.randn(B, C, H, W)
        batch_y = torch.zeros(B, 1, H, W, dtype=torch.long)
        datamodule.val_dataloader.return_value = [(batch_x, batch_y)]

        preds, y, x = run_tta_inference(model, datamodule)
        assert preds.shape == (B, H, W)
        assert y.shape == (B, H, W)
        assert x.shape == (B, C, H, W)


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------


class TestColorizeMask:
    def test_shape(self):
        mask = np.zeros((32, 32), dtype=int)
        out = _colorize_mask(mask, n_classes=3)
        assert out.shape == (32, 32, 3)

    def test_background_is_dark(self):
        mask = np.zeros((4, 4), dtype=int)
        out = _colorize_mask(mask, n_classes=3)
        assert out[0, 0].sum() < 100  # near-black


class TestDenormImage:
    def test_output_range(self):
        x = torch.randn(3, 32, 32)
        out = _denorm_image(x)
        assert out.dtype == np.uint8
        assert out.min() >= 0
        assert out.max() <= 255

    def test_output_shape(self):
        x = torch.randn(3, 16, 16)
        out = _denorm_image(x)
        assert out.shape == (16, 16)


class TestSaveComparisonImages:
    def test_saves_correct_number_of_files(self, tmp_path):
        N, C, H, W = 3, 3, 32, 32
        x = torch.randn(N, C, H, W)
        y = torch.zeros(N, H, W, dtype=torch.long)
        raw = torch.zeros(N, H, W, dtype=torch.long)
        pp = torch.zeros(N, H, W, dtype=torch.long)
        save_comparison_images(x, y, raw, pp, tmp_path / "imgs", n_classes=3)
        saved = list((tmp_path / "imgs").glob("*.png"))
        assert len(saved) == N

    def test_output_dir_created(self, tmp_path):
        x = torch.randn(1, 3, 8, 8)
        y = raw = pp = torch.zeros(1, 8, 8, dtype=torch.long)
        out_dir = tmp_path / "new_dir" / "sub"
        save_comparison_images(x, y, raw, pp, out_dir, n_classes=3)
        assert out_dir.exists()


# ---------------------------------------------------------------------------
# _find_training_config
# ---------------------------------------------------------------------------


class TestFindTrainingConfig:
    def test_finds_config_at_immediate_parent(self, tmp_path):
        """Config at <root>/.hydra/config.yaml is found from a checkpoint inside <root>."""
        hydra_dir = tmp_path / ".hydra"
        hydra_dir.mkdir()
        config_file = hydra_dir / "config.yaml"
        config_file.write_text("training: {}")

        ckpt = tmp_path / "best.ckpt"
        ckpt.write_text("")  # dummy file

        found = _find_training_config(ckpt)
        assert found == config_file

    def test_finds_config_several_levels_up(self, tmp_path):
        """Walks up multiple directory levels to find .hydra/config.yaml."""
        hydra_dir = tmp_path / ".hydra"
        hydra_dir.mkdir()
        config_file = hydra_dir / "config.yaml"
        config_file.write_text("training: {}")

        # Nest the checkpoint several levels deep
        deep_dir = (
            tmp_path / "logs" / "lightning_logs" / "version_0" / "checkpoints"
        )
        deep_dir.mkdir(parents=True)
        ckpt = deep_dir / "best.ckpt"
        ckpt.write_text("")

        found = _find_training_config(ckpt)
        assert found == config_file

    def test_raises_when_config_missing(self, tmp_path):
        """FileNotFoundError is raised if no .hydra/config.yaml exists anywhere above."""
        # Use a deeply nested path with no .hydra anywhere inside tmp_path
        deep_dir = tmp_path / "a" / "b" / "c"
        deep_dir.mkdir(parents=True)
        ckpt = deep_dir / "model.ckpt"
        ckpt.write_text("")

        with pytest.raises(FileNotFoundError, match=".hydra/config.yaml"):
            _find_training_config(ckpt)


# ---------------------------------------------------------------------------
# run_full_postprocessing
# ---------------------------------------------------------------------------


def _make_rfp_cfg(
    tta: bool = False, pipeline: bool = False, save_images: bool = False
):
    """Build a minimal OmegaConf config for run_full_postprocessing."""
    pipeline_list = [{"name": "HoleFilling", "init": {}}] if pipeline else None
    return OmegaConf.create(
        {
            "postprocessing": {
                "tta": tta,
                "pipeline": pipeline_list,
                "save_images": save_images,
            },
            "training": {
                "model": {"params": {"n_classes": 3}},
            },
        }
    )


class TestRunFullPostprocessing:
    def _make_outputs(
        self, B: int = 2, H: int = 8, W: int = 8, n_classes: int = 3
    ):
        return [
            {
                "preds": torch.zeros(B, H, W, dtype=torch.long),
                "y": torch.zeros(B, H, W, dtype=torch.long),
                "x": torch.zeros(B, n_classes, H, W),
            }
        ]

    def test_returns_summary_keys(self, tmp_path):
        cfg = _make_rfp_cfg()
        model = MagicMock()
        trainer = MagicMock()
        trainer.predict.return_value = self._make_outputs()
        datamodule = MagicMock()

        summary = run_full_postprocessing(
            model, trainer, datamodule, cfg, tmp_path
        )

        assert "baseline" in summary
        assert "postprocessed" in summary
        assert "delta" in summary
        assert "tta" in summary
        assert "pipeline" in summary

    def test_no_pipeline_skips_postprocessing(self, tmp_path):
        """When pipeline is None, pp_preds == raw preds → delta == 0 for all metrics."""
        cfg = _make_rfp_cfg(pipeline=False)
        model = MagicMock()
        trainer = MagicMock()
        trainer.predict.return_value = self._make_outputs()
        datamodule = MagicMock()

        summary = run_full_postprocessing(
            model, trainer, datamodule, cfg, tmp_path
        )

        for k, v in summary["delta"].items():
            assert v == 0.0, f"Expected delta 0 for {k}, got {v}"

    def test_with_pipeline(self, tmp_path):
        cfg = _make_rfp_cfg(pipeline=True)
        model = MagicMock()
        trainer = MagicMock()
        trainer.predict.return_value = self._make_outputs()
        datamodule = MagicMock()

        summary = run_full_postprocessing(
            model, trainer, datamodule, cfg, tmp_path
        )
        assert len(summary["pipeline"]) == 1

    @patch("src.segmentation.postprocess.save_comparison_images")
    def test_save_images_called_when_enabled(self, mock_save, tmp_path):
        cfg = _make_rfp_cfg(save_images=True)
        model = MagicMock()
        trainer = MagicMock()
        trainer.predict.return_value = self._make_outputs()
        datamodule = MagicMock()

        run_full_postprocessing(model, trainer, datamodule, cfg, tmp_path)
        mock_save.assert_called_once()

    @patch("src.segmentation.postprocess.save_comparison_images")
    def test_save_images_not_called_when_disabled(self, mock_save, tmp_path):
        cfg = _make_rfp_cfg(save_images=False)
        model = MagicMock()
        trainer = MagicMock()
        trainer.predict.return_value = self._make_outputs()
        datamodule = MagicMock()

        run_full_postprocessing(model, trainer, datamodule, cfg, tmp_path)
        mock_save.assert_not_called()

    @patch("src.segmentation.postprocess.run_tta_inference")
    def test_tta_path_uses_run_tta_inference(self, mock_tta, tmp_path):
        B, H, W, C = 2, 8, 8, 3
        mock_tta.return_value = (
            torch.zeros(B, H, W, dtype=torch.long),
            torch.zeros(B, H, W, dtype=torch.long),
            torch.zeros(B, C, H, W),
        )
        cfg = _make_rfp_cfg(tta=True)
        model = MagicMock()
        trainer = MagicMock()
        datamodule = MagicMock()

        run_full_postprocessing(model, trainer, datamodule, cfg, tmp_path)
        mock_tta.assert_called_once_with(model, datamodule)
