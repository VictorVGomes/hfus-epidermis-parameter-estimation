"""Unit tests for ResidualUNet architecture."""

import pytest
import torch

from src.models.architectures.residual_unet import ResidualBlock, ResidualUNet


class TestResidualBlock:
    def test_same_channels_no_projection(self):
        block = ResidualBlock(64, 64)
        x = torch.rand(2, 64, 32, 32)
        out = block(x)
        assert out.shape == x.shape

    def test_different_channels_uses_projection(self):
        block = ResidualBlock(32, 64)
        x = torch.rand(2, 32, 32, 32)
        out = block(x)
        assert out.shape == (2, 64, 32, 32)

    def test_residual_shortcut_identity(self):
        import torch.nn as nn

        block = ResidualBlock(64, 64)
        assert isinstance(block.shortcut, nn.Identity)

    def test_residual_shortcut_conv(self):
        import torch.nn as nn

        block = ResidualBlock(32, 64)
        assert isinstance(block.shortcut, nn.Sequential)


class TestResidualUNet:
    @pytest.mark.parametrize("bilinear", [True, False])
    def test_output_shape(self, bilinear):
        model = ResidualUNet(in_channels=3, n_classes=3, bilinear=bilinear)
        x = torch.rand(2, 3, 256, 256)
        out = model(x)
        assert out.shape == (2, 3, 256, 256)

    def test_output_shape_224(self):
        model = ResidualUNet(in_channels=3, n_classes=3)
        x = torch.rand(1, 3, 224, 224)
        out = model(x)
        assert out.shape == (1, 3, 224, 224)

    def test_single_channel_input(self):
        model = ResidualUNet(in_channels=1, n_classes=2)
        x = torch.rand(1, 1, 256, 256)
        out = model(x)
        assert out.shape == (1, 2, 256, 256)

    def test_groupnorm(self):
        model = ResidualUNet(in_channels=3, n_classes=3, groupnorm=True)
        x = torch.rand(2, 3, 256, 256)
        out = model(x)
        assert out.shape == (2, 3, 256, 256)

    def test_registered_in_registry(self):
        from src.models.architectures.factory import REG

        assert "ResidualUNet" in REG
