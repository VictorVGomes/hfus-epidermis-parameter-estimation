"""Tests for DINOv3Segmentation."""

import pytest
import torch

from src.models.architectures.dinov3 import DINOv3Segmentation


class TestDINOv3Segmentation:
    def test_forward_valid_size(self):
        model = DINOv3Segmentation(in_channels=1, n_classes=3)
        x = torch.rand(1, 1, 256, 256)  # 256 % 16 == 0
        out = model(x)
        assert out.shape == (1, 3, 256, 256)

    def test_grayscale_adapter(self):
        model = DINOv3Segmentation(in_channels=1, n_classes=3)
        x = torch.rand(1, 1, 256, 256)
        assert model.adapter(x).shape == (1, 3, 256, 256)

    def test_invalid_size_raises(self):
        model = DINOv3Segmentation()
        x = torch.rand(1, 3, 200, 200)  # not divisible by 16
        with pytest.raises(AssertionError):
            model(x)

    def test_partial_freeze(self):
        """With n_unfreeze=3, last 3 blocks trainable; rest frozen."""
        model = DINOv3Segmentation(n_unfreeze=3)
        inner = getattr(model.backbone, "model", model.backbone)
        blocks = list(inner.blocks)
        # Last 3 blocks must have at least one trainable param
        for block in blocks[-3:]:
            assert any(p.requires_grad for p in block.parameters())
        # Blocks before the last 3 should all be frozen
        for block in blocks[:-3]:
            assert all(not p.requires_grad for p in block.parameters())

    def test_fully_frozen_backbone(self):
        """With n_unfreeze=0, all backbone params frozen."""
        model = DINOv3Segmentation(n_unfreeze=0)
        assert all(not p.requires_grad for p in model.backbone.parameters())

    def test_decoder_always_trainable(self):
        model = DINOv3Segmentation(n_unfreeze=0)
        assert all(p.requires_grad for p in model.decoder.parameters())
        assert all(p.requires_grad for p in model.projectors.parameters())

    def test_get_parameter_groups_structure(self):
        """get_parameter_groups returns two groups: decoder and backbone."""
        model = DINOv3Segmentation(n_unfreeze=3, backbone_lr_scale=0.1)
        groups = model.get_parameter_groups(base_lr=5e-4)
        assert len(groups) == 2
        lrs = sorted(g["lr"] for g in groups)
        assert lrs[1] == pytest.approx(5e-4)
        assert lrs[0] == pytest.approx(5e-5)  # 5e-4 * 0.1

    def test_get_parameter_groups_fully_frozen(self):
        """With n_unfreeze=0, only one group (decoder; no backbone params)."""
        model = DINOv3Segmentation(n_unfreeze=0)
        groups = model.get_parameter_groups(base_lr=5e-4)
        assert len(groups) == 1

    def test_output_channels(self):
        for n in (2, 3, 5):
            model = DINOv3Segmentation(n_classes=n)
            x = torch.rand(1, 3, 224, 224)
            assert model(x).shape[1] == n
