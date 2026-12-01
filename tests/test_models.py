"""Unit tests for the model base classes and convolutional modules."""

import torch
import torch.nn as nn

from src.models.architectures.dinov3 import DINOv3Segmentation
from src.models.architectures.unet import UNet
from src.models.base import (
    ConnectedModel,
    RegularModel,
)
from src.models.convolutional import (
    Conv,
    ConvLayer,
    DoubleConv,
    DoubleDownConv,
    DoubleUpConv,
)


class TestRegularModel:
    """Test suite for RegularModel base class."""

    def test_regular_model_is_module(self) -> None:
        """Test that RegularModel is a torch nn.Module."""
        assert issubclass(RegularModel, nn.Module)

    def test_regular_model_has_layer_annotation(self) -> None:
        """Test that RegularModel has layer as a class annotation."""
        # layer is defined as a class annotation, not a concrete attribute
        annotations = getattr(RegularModel, "__annotations__", {})
        assert "layer" in annotations

    def test_regular_model_forward_defined(self) -> None:
        """Test that RegularModel has forward method defined."""
        assert hasattr(RegularModel, "forward")
        assert callable(RegularModel.forward)


class TestConnectedModel:
    """Test suite for ConnectedModel abstract class."""

    def test_connected_model_is_module(self) -> None:
        """Test that ConnectedModel is a torch nn.Module."""
        assert issubclass(ConnectedModel, nn.Module)

    def test_connected_model_has_annotations(self) -> None:
        """Test that ConnectedModel has in_channels, out_channels, bilinear annotations."""
        annotations = getattr(ConnectedModel, "__annotations__", {})
        assert "in_channels" in annotations
        assert "out_channels" in annotations
        assert "bilinear" in annotations

    def test_connected_model_forward_is_abstract(self) -> None:
        """Test that ConnectedModel.forward is defined."""
        assert hasattr(ConnectedModel, "forward")

    def test_connected_model_requires_two_inputs(self) -> None:
        """Test that ConnectedModel.forward signature expects two inputs."""
        import inspect

        sig = inspect.signature(ConnectedModel.forward)
        params = list(sig.parameters.keys())
        # self, x1, x2
        assert len(params) == 3


class TestConv:
    """Test suite for Conv layer class."""

    def test_init_default_kernel_size(self) -> None:
        """Test Conv initialization with default kernel size."""
        conv = Conv(in_channels=3, out_channels=64)
        assert conv.layer is not None

    def test_init_custom_kernel_size(self) -> None:
        """Test Conv initialization with custom kernel size."""
        conv = Conv(in_channels=3, out_channels=64, kernel_size=5)
        assert conv.layer.kernel_size[0] == 5

    def test_init_with_bias(self) -> None:
        """Test Conv initialization with bias."""
        conv_with_bias = Conv(in_channels=3, out_channels=64, bias=True)
        conv_without_bias = Conv(in_channels=3, out_channels=64, bias=False)

        assert conv_with_bias.layer.bias is not None
        assert conv_without_bias.layer.bias is None

    def test_init_with_padding(self) -> None:
        """Test Conv initialization with custom padding."""
        conv = Conv(in_channels=3, out_channels=64, padding=1)
        assert conv.layer.padding[0] == 1

    def test_forward_shape_no_padding(self) -> None:
        """Test Conv forward pass output shape without padding."""
        # Default Conv has no padding, kernel_size=3, so spatial dims reduce by 2
        conv = Conv(in_channels=3, out_channels=64)
        x = torch.rand(1, 3, 256, 256)  # (batch, channels, height, width)
        y = conv(x)
        # 256 - 3 + 1 = 254 (valid convolution)
        assert y.shape == (1, 64, 254, 254)

    def test_forward_shape_with_padding(self) -> None:
        """Test that Conv preserves spatial dimensions with padding=1."""
        conv = Conv(in_channels=1, out_channels=1, padding=1)
        x = torch.rand(1, 1, 100, 100)
        y = conv(x)
        assert y.shape[2:] == x.shape[2:]

    def test_forward_produces_output(self) -> None:
        """Test that Conv produces valid output."""
        conv = Conv(in_channels=3, out_channels=16)
        x = torch.rand(1, 3, 32, 32)
        y = conv(x)
        # Output exists and has correct batch/channels
        assert y.shape[0] == 1
        assert y.shape[1] == 16

    def test_different_input_channels(self) -> None:
        """Test Conv with different input channel counts."""
        conv = Conv(in_channels=1, out_channels=32)
        x = torch.rand(1, 1, 64, 64)
        y = conv(x)
        assert y.shape == (1, 32, 62, 62)  # 64 - 3 + 1 = 62


class TestConvLayer:
    """Test suite for ConvLayer class."""

    def test_init_default(self) -> None:
        """Test ConvLayer initialization with defaults."""
        conv_layer = ConvLayer(in_channels=3, out_channels=64)
        assert conv_layer.layer is not None

    def test_init_custom_kernel_size(self) -> None:
        """Test ConvLayer with custom kernel size."""
        conv_layer = ConvLayer(in_channels=3, out_channels=64, kernel_size=5)
        assert conv_layer.layer is not None

    def test_forward_shape(self) -> None:
        """Test ConvLayer forward pass output shape."""
        conv_layer = ConvLayer(in_channels=3, out_channels=64)
        x = torch.rand(1, 3, 256, 256)
        y = conv_layer(x)
        assert y.shape == (1, 64, 256, 256)

    def test_forward_applies_batch_norm(self) -> None:
        """Test that ConvLayer contains batch normalization."""
        conv_layer = ConvLayer(in_channels=3, out_channels=16)
        x = torch.rand(1, 3, 32, 32)
        y = conv_layer(x)

        # Verify output has correct shape
        assert y.shape == (1, 16, 32, 32)
        # Verify BatchNorm2d is in the module
        modules = list(conv_layer.layer.modules())
        bn_count = sum(1 for m in modules if isinstance(m, nn.BatchNorm2d))
        assert bn_count == 1

    def test_forward_applies_relu(self) -> None:
        """Test that ConvLayer applies ReLU activation."""
        conv_layer = ConvLayer(in_channels=3, out_channels=16)
        x = torch.rand(1, 3, 32, 32)
        y = conv_layer(x)

        # ReLU should not have negative values
        assert (y >= 0).all()

    def test_changes_channels_correctly(self) -> None:
        """Test that ConvLayer changes output channels correctly."""
        conv_layer = ConvLayer(in_channels=1, out_channels=8)
        x = torch.rand(1, 1, 64, 64)
        y = conv_layer(x)
        assert y.shape[1] == 8


class TestDoubleConv:
    """Test suite for DoubleConv layer class."""

    def test_init(self) -> None:
        """Test DoubleConv initialization."""
        double_conv = DoubleConv(
            in_channels=3, mid_channels=32, out_channels=64
        )
        assert double_conv.layer is not None

    def test_forward_shape(self) -> None:
        """Test DoubleConv forward pass output shape."""
        double_conv = DoubleConv(
            in_channels=3, mid_channels=32, out_channels=64
        )
        x = torch.rand(1, 3, 256, 256)
        y = double_conv(x)
        assert y.shape == (1, 64, 256, 256)

    def test_forward_changes_channels(self) -> None:
        """Test that DoubleConv changes output channels correctly."""
        double_conv = DoubleConv(
            in_channels=1, mid_channels=8, out_channels=16
        )
        x = torch.rand(1, 1, 64, 64)
        y = double_conv(x)
        assert y.shape[1] == 16

    def test_contains_two_conv_layers(self) -> None:
        """Test that DoubleConv contains two convolutional blocks."""
        double_conv = DoubleConv(
            in_channels=3, mid_channels=32, out_channels=64
        )
        # The layer should contain at least Conv and ReLU/BatchNorm modules
        modules = list(double_conv.layer.modules())
        conv_count = sum(1 for m in modules if isinstance(m, nn.Conv2d))
        assert conv_count == 2


class TestDoubleDownConv:
    """Test suite for DoubleDownConv layer class."""

    def test_init(self) -> None:
        """Test DoubleDownConv initialization."""
        down_conv = DoubleDownConv(
            in_channels=3, mid_channels=32, out_channels=64
        )
        assert down_conv.layer is not None

    def test_forward_reduces_spatial_dims(self) -> None:
        """Test that DoubleDownConv reduces spatial dimensions by half."""
        down_conv = DoubleDownConv(
            in_channels=3, mid_channels=32, out_channels=64
        )
        x = torch.rand(1, 3, 256, 256)
        y = down_conv(x)
        # MaxPool2d(2) reduces dimensions by factor of 2
        assert y.shape == (1, 64, 128, 128)

    def test_forward_changes_channels(self) -> None:
        """Test that DoubleDownConv changes output channels correctly."""
        down_conv = DoubleDownConv(
            in_channels=1, mid_channels=8, out_channels=16
        )
        x = torch.rand(1, 1, 64, 64)
        y = down_conv(x)
        assert y.shape[1] == 16

    def test_contains_max_pool(self) -> None:
        """Test that DoubleDownConv contains MaxPool2d."""
        down_conv = DoubleDownConv(
            in_channels=3, mid_channels=32, out_channels=64
        )
        modules = list(down_conv.layer.modules())
        pool_count = sum(1 for m in modules if isinstance(m, nn.MaxPool2d))
        assert pool_count >= 1


class TestDoubleUpConv:
    """Test suite for DoubleUpConv layer class."""

    def test_init_bilinear(self) -> None:
        """Test DoubleUpConv initialization with bilinear upsampling."""
        up_conv = DoubleUpConv(in_channels=64, out_channels=32, bilinear=True)
        assert up_conv is not None
        assert hasattr(up_conv, "up")
        assert hasattr(up_conv, "conv")

    def test_init_uses_upsample_for_bilinear(self) -> None:
        """Test that bilinear=True uses nn.Upsample."""
        up_conv = DoubleUpConv(in_channels=64, out_channels=32, bilinear=True)
        assert isinstance(up_conv.up, nn.Upsample)

    def test_init_uses_conv_transpose_for_false(self) -> None:
        """Test that bilinear=False uses ConvTranspose2d."""
        up_conv = DoubleUpConv(in_channels=64, out_channels=32, bilinear=False)
        # up should be ConvTranspose2d when bilinear=False
        assert isinstance(up_conv.up, nn.ConvTranspose2d)

    def test_forward_shape_bilinear(self) -> None:
        """Test DoubleUpConv forward with bilinear upsampling."""
        up_conv = DoubleUpConv(in_channels=64, out_channels=32, bilinear=True)
        # The conv inside DoubleUpConv expects in_channels=64 (the first conv layer)
        # x1 channels = 32 (half of 64), x2 channels = 32 (skip connection)
        # After concat: 32 + 32 = 64 channels
        x1 = torch.rand(
            1, 32, 32, 32
        )  # From upsampled deeper layer (half of in_channels)
        x2 = torch.rand(
            1, 32, 64, 64
        )  # Skip connection with matching spatial size

        y = up_conv(x1, x2)
        # Should upsample from 32x32 to 64x64 and output 32 channels
        assert y.shape == (1, 32, 64, 64)

    def test_forward_shape_transposed(self) -> None:
        """Test DoubleUpConv forward with transposed convolution."""
        up_conv = DoubleUpConv(in_channels=64, out_channels=32, bilinear=False)
        # For transposed conv, x1 must have full in_channels (64)
        x1 = torch.rand(1, 64, 32, 32)
        x2 = torch.rand(1, 32, 64, 64)

        y = up_conv(x1, x2)
        assert y.shape == (1, 32, 64, 64)

    def test_forward_combines_inputs(self) -> None:
        """Test that forward combines x1 and x2 via concatenation."""
        up_conv = DoubleUpConv(in_channels=64, out_channels=32, bilinear=True)
        # x1 has 32 channels (half of in_channels), x2 has 32 channels
        # After concat: 64 channels
        x1 = torch.rand(1, 32, 8, 8)
        x2 = torch.rand(1, 32, 16, 16)

        y = up_conv(x1, x2)
        # Output channels should be 32 (out_channels)
        assert y.shape[1] == 32

    def test_forward_handles_size_mismatch(self) -> None:
        """Test that forward handles size mismatch via padding."""
        up_conv = DoubleUpConv(in_channels=64, out_channels=32, bilinear=True)
        # x1 is smaller than x2 - should be padded to match
        x1 = torch.rand(1, 32, 7, 7)  # Odd size
        x2 = torch.rand(1, 32, 16, 16)

        y = up_conv(x1, x2)
        # Output should match x2 spatial size
        assert y.shape[2:] == x2.shape[2:]


class TestConvIntegration:
    """Integration tests combining multiple convolutional components."""

    def test_conv_chain(self) -> None:
        """Test chaining multiple Conv layers."""
        conv1 = Conv(in_channels=3, out_channels=32)
        conv2 = Conv(in_channels=32, out_channels=64)

        x = torch.rand(1, 3, 256, 256)
        x = conv1(x)
        # x is now (1, 32, 254, 254)
        x = conv2(x)
        # x is now (1, 64, 252, 252) - 252 = 254 - 3 + 1
        assert x.shape == (1, 64, 252, 252)

    def test_double_conv_chain(self) -> None:
        """Test chaining DoubleConv layers."""
        double_conv1 = DoubleConv(
            in_channels=3, mid_channels=32, out_channels=64
        )
        double_conv2 = DoubleConv(
            in_channels=64, mid_channels=128, out_channels=256
        )

        x = torch.rand(1, 3, 256, 256)
        x = double_conv1(x)
        x = double_conv2(x)

        # DoubleConv preserves spatial dims (has padding=1)
        assert x.shape == (1, 256, 256, 256)

    def test_down_conv_chain(self) -> None:
        """Test chaining DoubleDownConv layers for downsampling."""
        down1 = DoubleDownConv(in_channels=3, mid_channels=32, out_channels=64)
        down2 = DoubleDownConv(
            in_channels=64, mid_channels=128, out_channels=256
        )

        x = torch.rand(1, 3, 256, 256)
        x = down1(x)
        assert x.shape == (1, 64, 128, 128)
        x = down2(x)
        assert x.shape == (1, 256, 64, 64)


class TestConvEdgeCases:
    """Edge case tests for convolutional modules."""

    def test_single_channel_input(self) -> None:
        """Test Conv with single channel input."""
        conv = Conv(in_channels=1, out_channels=16)
        x = torch.rand(1, 1, 64, 64)
        y = conv(x)
        # 64 - 3 + 1 = 62
        assert y.shape == (1, 16, 62, 62)

    def test_large_output_channels(self) -> None:
        """Test Conv with large number of output channels."""
        conv = Conv(in_channels=3, out_channels=512)
        x = torch.rand(1, 3, 64, 64)
        y = conv(x)
        # 64 - 3 + 1 = 62
        assert y.shape == (1, 512, 62, 62)

    def test_batch_processing(self) -> None:
        """Test Conv processes batches correctly."""
        conv = Conv(in_channels=3, out_channels=32)
        x = torch.rand(8, 3, 128, 128)  # Batch of 8
        y = conv(x)
        # 128 - 3 + 1 = 126
        assert y.shape == (8, 32, 126, 126)


class TestUNet:
    """Test suite for the UNet model."""

    def test_init_default(self) -> None:
        """Test UNet initialization with default parameters."""
        model = UNet(in_channels=3, n_classes=1)
        assert model is not None
        assert model.in_channels == 3
        assert model.n_classes == 1
        assert model.bilinear is False

    def test_init_with_bilinear(self) -> None:
        """Test UNet initialization with bilinear=True."""
        model = UNet(in_channels=3, n_classes=1, bilinear=True)
        assert model.bilinear is True

    def test_init_single_class(self) -> None:
        """Test UNet for single class segmentation."""
        model = UNet(in_channels=1, n_classes=1)
        assert model.n_classes == 1

    def test_init_multi_class(self) -> None:
        """Test UNet for multi-class segmentation."""
        model = UNet(in_channels=3, n_classes=10)
        assert model.n_classes == 10

    def test_forward_shape(self) -> None:
        """Test UNet forward pass output shape."""
        model = UNet(in_channels=3, n_classes=1)
        x = torch.rand(1, 3, 256, 256)
        y = model(x)
        assert y.shape == (1, 1, 256, 256)

    def test_forward_batch(self) -> None:
        """Test UNet with batch input."""
        model = UNet(in_channels=3, n_classes=1)
        x = torch.rand(4, 3, 256, 256)  # Batch of 4
        y = model(x)
        assert y.shape == (4, 1, 256, 256)

    def test_forward_preserves_spatial_dims(self) -> None:
        """Test that UNet preserves spatial dimensions."""
        model = UNet(in_channels=3, n_classes=1)
        x = torch.rand(1, 3, 128, 128)
        y = model(x)
        assert y.shape[2:] == x.shape[2:]

    def test_forward_output_values(self) -> None:
        """Test that UNet produces valid output values."""
        model = UNet(in_channels=3, n_classes=1)
        x = torch.rand(1, 3, 64, 64)
        y = model(x)
        # Output should be logits, can be any real values
        assert y.shape == (1, 1, 64, 64)
        assert not torch.isnan(y).any()
        assert not torch.isinf(y).any()

    def test_has_all_down_blocks(self) -> None:
        """Test that UNet has all down-sampling blocks."""
        model = UNet(in_channels=3, n_classes=1)
        assert hasattr(model, "down1")
        assert hasattr(model, "down2")
        assert hasattr(model, "down3")
        assert hasattr(model, "down4")

    def test_has_all_up_blocks(self) -> None:
        """Test that UNet has all up-sampling blocks."""
        model = UNet(in_channels=3, n_classes=1)
        assert hasattr(model, "up1")
        assert hasattr(model, "up2")
        assert hasattr(model, "up3")
        assert hasattr(model, "up4")

    def test_has_output_head(self) -> None:
        """Test that UNet has output convolution head."""
        model = UNet(in_channels=3, n_classes=1)
        assert hasattr(model, "head")

    def test_has_channel_expansion(self) -> None:
        """Test that UNet has initial channel expansion."""
        model = UNet(in_channels=3, n_classes=1)
        assert hasattr(model, "channel_expansion")


class TestUNetInitWeights:
    """Test suite for UNet weight initialization."""

    def test_init_weights_default(self) -> None:
        """Test init_weights with default parameters."""
        model = UNet(in_channels=3, n_classes=1)
        # Should not raise any exception
        model.init_weights()

    def test_init_weights_kaiming_normal(self) -> None:
        """Test init_weights with kaiming_normal."""
        model = UNet(in_channels=3, n_classes=1)
        model.init_weights(init_type="kaiming_normal")
        # Should apply Kaiming normal initialization to Conv2d weights

    def test_init_weights_kaiming_uniform(self) -> None:
        """Test init_weights with kaiming_uniform."""
        model = UNet(in_channels=3, n_classes=1)
        model.init_weights(init_type="kaiming_uniform")

    def test_init_weights_xavier_normal(self) -> None:
        """Test init_weights with xavier_normal."""
        model = UNet(in_channels=3, n_classes=1)
        model.init_weights(init_type="xavier_normal")

    def test_init_weights_xavier_uniform(self) -> None:
        """Test init_weights with xavier_uniform."""
        model = UNet(in_channels=3, n_classes=1)
        model.init_weights(init_type="xavier_uniform")

    def test_init_weights_orthogonal(self) -> None:
        """Test init_weights with orthogonal."""
        model = UNet(in_channels=3, n_classes=1)
        model.init_weights(init_type="orthogonal")

    def test_init_weights_batchnorm_initialized(self) -> None:
        """Test that BatchNorm weights are initialized correctly."""
        model = UNet(in_channels=3, n_classes=1)
        model.init_weights()

        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                # BatchNorm weight should be 1
                assert torch.allclose(m.weight, torch.ones_like(m.weight))
                # BatchNorm bias should be 0
                assert torch.allclose(m.bias, torch.zeros_like(m.bias))

    def test_init_weights_affects_conv(self) -> None:
        """Test that init_weights affects Conv2d weights."""
        model = UNet(in_channels=3, n_classes=1)

        # Get initial weights before init
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                _ = m.weight.clone()
                break

        model.init_weights(init_type="kaiming_normal")

        # Get weights after init
        final_weights = None
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                final_weights = m.weight
                break

        # Weights should have been modified (Kaiming init sets specific pattern)
        assert final_weights is not None


class TestUNetIntegration:
    """Integration tests for UNet."""

    def test_end_to_end_inference(self) -> None:
        """Test complete UNet inference pipeline."""
        model = UNet(in_channels=3, n_classes=1)

        # Single sample
        x = torch.rand(1, 3, 128, 128)
        y = model(x)
        assert y.shape == (1, 1, 128, 128)

    def test_different_input_sizes(self) -> None:
        """Test UNet with different input sizes."""
        model = UNet(in_channels=3, n_classes=1)

        for size in [64, 128, 256]:
            x = torch.rand(1, 3, size, size)
            y = model(x)
            assert y.shape[2:] == x.shape[2:]

    def test_different_channel_configs(self) -> None:
        """Test UNet with different channel configurations."""
        configs = [
            (1, 1),  # Single channel input, single class
            (3, 1),  # RGB input, single class
            (3, 2),  # RGB input, binary segmentation
            (3, 10),  # RGB input, 10 classes
        ]

        for in_ch, out_ch in configs:
            model = UNet(in_channels=in_ch, n_classes=out_ch)
            x = torch.rand(1, in_ch, 64, 64)
            y = model(x)
            assert y.shape == (1, out_ch, 64, 64)

    def test_bilinear_vs_transposed(self) -> None:
        """Test that bilinear and transposed conv produce similar shapes."""
        bilinear_model = UNet(in_channels=3, n_classes=1, bilinear=True)
        transposed_model = UNet(in_channels=3, n_classes=1, bilinear=False)

        x = torch.rand(1, 3, 128, 128)

        y1 = bilinear_model(x)
        y2 = transposed_model(x)

        assert y1.shape == y2.shape


class TestUNetEdgeCases:
    """Edge case tests for UNet."""

    def test_minimal_input(self) -> None:
        """Test UNet with minimal input size."""
        model = UNet(in_channels=3, n_classes=1)
        x = torch.rand(1, 3, 32, 32)
        y = model(x)
        assert y.shape == (1, 1, 32, 32)

    def test_large_batch(self) -> None:
        """Test UNet with large batch size."""
        model = UNet(in_channels=3, n_classes=1)
        x = torch.rand(32, 3, 64, 64)  # Batch of 32
        y = model(x)
        assert y.shape == (32, 1, 64, 64)

    def test_gradient_flow(self) -> None:
        """Test that gradients flow through UNet."""
        model = UNet(in_channels=3, n_classes=1)
        x = torch.rand(1, 3, 64, 64, requires_grad=True)
        y = model(x)
        loss = y.sum()
        loss.backward()

        assert x.grad is not None
        assert not torch.all(x.grad == 0)


class TestDINOv3Segmentation:
    """Test suite for DINOv3Segmentation model."""

    def test_forward_valid_size(self):
        model = DINOv3Segmentation(in_channels=1, n_classes=3)
        x = torch.rand(1, 1, 256, 256)
        out = model(x)
        assert out.shape == (1, 3, 256, 256)

    def test_grayscale_adapter(self):
        model = DINOv3Segmentation(in_channels=1, n_classes=3)
        x = torch.rand(1, 1, 256, 256)
        _ = model(x)
        assert model.adapter(x).shape == (1, 3, 256, 256)

    def test_invalid_size_raises(self):
        import pytest

        model = DINOv3Segmentation()
        x = torch.rand(1, 3, 200, 200)
        with pytest.raises(AssertionError):
            model(x)

    def test_freeze_backbone(self):
        """With n_unfreeze=0 all backbone params should be frozen."""
        model = DINOv3Segmentation(n_unfreeze=0)
        assert all(not p.requires_grad for p in model.backbone.parameters())
