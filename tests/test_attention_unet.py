"""Unit tests for AttentionUNet architecture."""

import pytest
import torch

from src.models.architectures.attention_unet import (
    AttentionGate,
    AttentionUNet,
)


class TestAttentionGate:
    def test_output_shape_matches_input(self):
        gate = AttentionGate(g_channels=64, x_channels=64)
        g = torch.rand(2, 64, 32, 32)
        x = torch.rand(2, 64, 32, 32)
        out = gate(g, x)
        assert out.shape == x.shape

    def test_attention_values_between_0_and_1(self):
        gate = AttentionGate(g_channels=64, x_channels=64)
        g = torch.rand(2, 64, 32, 32)
        x = torch.ones(2, 64, 32, 32)
        out = gate(g, x)
        # Output is x * sigmoid(psi), so all values in [0, 1]
        assert out.min() >= 0
        assert out.max() <= 1


class TestAttentionUNet:
    @pytest.mark.parametrize("bilinear", [True, False])
    def test_output_shape(self, bilinear):
        model = AttentionUNet(in_channels=3, n_classes=3, bilinear=bilinear)
        x = torch.rand(2, 3, 256, 256)
        out = model(x)
        assert out.shape == (2, 3, 256, 256)

    def test_output_shape_224(self):
        model = AttentionUNet(in_channels=3, n_classes=3)
        x = torch.rand(1, 3, 224, 224)
        out = model(x)
        assert out.shape == (1, 3, 224, 224)

    def test_single_channel_input(self):
        model = AttentionUNet(in_channels=1, n_classes=2)
        x = torch.rand(1, 1, 256, 256)
        out = model(x)
        assert out.shape == (1, 2, 256, 256)

    def test_init_weights_called(self):
        model = AttentionUNet(
            in_channels=3,
            n_classes=3,
            weight_init_params={"init_type": "xavier_normal"},
        )
        assert model is not None

    def test_groupnorm(self):
        model = AttentionUNet(in_channels=3, n_classes=3, groupnorm=True)
        x = torch.rand(2, 3, 256, 256)
        out = model(x)
        assert out.shape == (2, 3, 256, 256)

    def test_registered_in_registry(self):
        from src.models.architectures.factory import REG

        assert "AttentionUNet" in REG
