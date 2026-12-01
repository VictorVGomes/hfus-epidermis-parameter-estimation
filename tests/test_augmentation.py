"""Tests for data augmentation module."""

import pytest
import torch

from src.data.augmentation.geometric import (
    Normalize,
    RandomBrightness,
    RandomContrast,
    RandomElasticDeformation,
    RandomHorizontalFlip,
    RandomRotation,
    RandomVerticalFlip,
)


class TestRandomHorizontalFlip:
    """Test horizontal flip augmentation."""

    def test_no_flip_when_p_is_zero(self):
        """Test that flip never happens when p=0."""
        flip = RandomHorizontalFlip(p=0.0)
        x = torch.randn(3, 64, 64)
        y = torch.randn(1, 64, 64)

        x_out, y_out = flip(x, y)

        assert torch.allclose(x, x_out)
        assert torch.allclose(y, y_out)

    def test_always_flip_when_p_is_one(self):
        """Test that flip always happens when p=1."""
        flip = RandomHorizontalFlip(p=1.0)
        x = torch.arange(12).reshape(1, 3, 4).float()
        y = torch.arange(12).reshape(1, 3, 4).float()

        x_out, y_out = flip(x, y)

        # Check that x is flipped horizontally
        expected_x = torch.flip(x, dims=[-1])
        expected_y = torch.flip(y, dims=[-1])

        assert torch.allclose(x_out, expected_x)
        assert torch.allclose(y_out, expected_y)

    def test_same_transform_applied_to_x_and_y(self):
        """Test that same flip is applied to both x and y."""
        flip = RandomHorizontalFlip(p=1.0)
        x = torch.randn(3, 64, 64)
        y = torch.randn(1, 64, 64)

        x_out, y_out = flip(x, y)

        # Both should be flipped
        assert torch.allclose(x_out, torch.flip(x, dims=[-1]))
        assert torch.allclose(y_out, torch.flip(y, dims=[-1]))


class TestRandomVerticalFlip:
    """Test vertical flip augmentation."""

    def test_no_flip_when_p_is_zero(self):
        """Test that flip never happens when p=0."""
        flip = RandomVerticalFlip(p=0.0)
        x = torch.randn(3, 64, 64)
        y = torch.randn(1, 64, 64)

        x_out, y_out = flip(x, y)

        assert torch.allclose(x, x_out)
        assert torch.allclose(y, y_out)

    def test_always_flip_when_p_is_one(self):
        """Test that flip always happens when p=1."""
        flip = RandomVerticalFlip(p=1.0)
        x = torch.randn(3, 64, 64)
        y = torch.randn(1, 64, 64)

        x_out, y_out = flip(x, y)

        expected_x = torch.flip(x, dims=[-2])
        expected_y = torch.flip(y, dims=[-2])

        assert torch.allclose(x_out, expected_x)
        assert torch.allclose(y_out, expected_y)


class TestRandomRotation:
    """Test rotation augmentation."""

    def test_no_rotation_when_p_is_zero(self):
        """Test that rotation never happens when p=0."""
        rot = RandomRotation(degrees=15, p=0.0)
        x = torch.randn(3, 64, 64)
        y = torch.randn(1, 64, 64)

        x_out, y_out = rot(x, y)

        assert torch.allclose(x, x_out)
        assert torch.allclose(y, y_out)

    def test_rotation_changes_shape(self):
        """Test that rotation preserves shape."""
        rot = RandomRotation(degrees=15, p=1.0)
        x = torch.randn(3, 64, 64)
        y = torch.randn(1, 64, 64)

        x_out, y_out = rot(x, y)

        assert x_out.shape == x.shape
        assert y_out.shape == y.shape

    def test_invalid_degrees_raises_error(self):
        """Test that negative degrees raises error."""
        with pytest.raises(ValueError, match="Degrees must be non-negative"):
            RandomRotation(degrees=-10)

    def test_invalid_probability_raises_error(self):
        """Test that invalid probability raises error."""
        with pytest.raises(ValueError, match="Probability p must be in"):
            RandomHorizontalFlip(p=1.5)


class TestRandomBrightness:
    def test_no_change_when_p_zero(self):
        aug = RandomBrightness(max_delta=0.3, p=0.0)
        x = torch.rand(3, 64, 64)
        y = torch.rand(1, 64, 64)
        x_out, y_out = aug(x, y)
        assert torch.allclose(x_out, x)
        assert torch.allclose(y_out, y)

    def test_always_applied_when_p_one(self):
        aug = RandomBrightness(max_delta=0.5, p=1.0)
        x = torch.rand(3, 64, 64)
        y = torch.rand(1, 64, 64)
        x_out, y_out = aug(x, y)
        assert x_out.shape == x.shape
        assert torch.allclose(y_out, y)

    def test_output_shape(self):
        aug = RandomBrightness(p=1.0)
        x = torch.rand(3, 64, 64)
        y = torch.rand(1, 64, 64)
        x_out, y_out = aug(x, y)
        assert x_out.shape == x.shape
        assert y_out.shape == y.shape


class TestRandomContrast:
    def test_no_change_when_p_zero(self):
        aug = RandomContrast(max_delta=0.3, p=0.0)
        x = torch.rand(3, 64, 64)
        y = torch.rand(1, 64, 64)
        x_out, y_out = aug(x, y)
        assert torch.allclose(x_out, x)
        assert torch.allclose(y_out, y)

    def test_output_shape(self):
        aug = RandomContrast(p=1.0)
        x = torch.rand(3, 64, 64)
        y = torch.rand(1, 64, 64)
        x_out, y_out = aug(x, y)
        assert x_out.shape == x.shape
        assert y_out.shape == y.shape


class TestRandomElasticDeformation:
    def test_no_change_when_p_zero(self):
        aug = RandomElasticDeformation(p=0.0)
        x = torch.rand(3, 64, 64)
        y = torch.rand(1, 64, 64)
        x_out, y_out = aug(x, y)
        assert torch.allclose(x_out, x)
        assert torch.allclose(y_out, y)

    def test_output_shape(self):
        aug = RandomElasticDeformation(alpha=10, sigma=3, p=1.0)
        x = torch.rand(3, 64, 64)
        y = torch.rand(1, 64, 64)
        x_out, y_out = aug(x, y)
        assert x_out.shape == x.shape
        assert y_out.shape == y.shape

    def test_repr(self):
        aug = RandomElasticDeformation(alpha=20, sigma=4, p=0.5)
        assert "RandomElasticDeformation" in repr(aug)


class TestNormalize:
    def test_output_shape_unchanged(self):
        norm = Normalize()
        x = torch.rand(3, 64, 64)
        y = torch.rand(1, 64, 64)
        x_out, y_out = norm(x, y)
        assert x_out.shape == x.shape
        assert y_out.shape == y.shape

    def test_y_unchanged(self):
        """Normalize must NOT modify the label tensor."""
        norm = Normalize()
        x = torch.rand(3, 32, 32)
        y = torch.rand(1, 32, 32)
        _, y_out = norm(x, y)
        assert torch.equal(y_out, y)

    def test_default_imagenet_stats(self):
        """With all-zeros input, output should equal -mean/std (ImageNet defaults)."""
        norm = Normalize()
        x = torch.zeros(3, 1, 1)
        y = torch.zeros(1, 1, 1)
        x_out, _ = norm(x, y)
        imagenet_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        imagenet_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        expected = -imagenet_mean / imagenet_std
        assert torch.allclose(x_out, expected, atol=1e-5)

    def test_custom_mean_std(self):
        """Custom mean/std must be applied correctly."""
        norm = Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        x = torch.ones(3, 4, 4)
        y = torch.zeros(1, 4, 4)
        x_out, _ = norm(x, y)
        # (1.0 - 0.5) / 0.5 == 1.0
        assert torch.allclose(x_out, torch.ones(3, 4, 4), atol=1e-5)

    def test_normalised_values_differ_from_input(self):
        """Normalisation should change non-trivially normalised pixel values."""
        norm = Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        x = torch.rand(3, 32, 32)
        y = torch.zeros(1, 32, 32)
        x_out, _ = norm(x, y)
        assert not torch.allclose(x_out, x)

    def test_repr_contains_class_name(self):
        norm = Normalize()
        assert "Normalize" in repr(norm)


class TestAugmentationIntegration:
    """Integration tests for augmentation pipeline."""

    def test_multiple_augmentations_chained(self):
        """Test that multiple augmentations can be chained."""
        flip = RandomHorizontalFlip(p=1.0)
        rot = RandomRotation(degrees=15, p=0.0)  # No rotation

        x = torch.randn(3, 64, 64)
        y = torch.randn(1, 64, 64)
        x_orig = x.clone()

        # Apply flip
        x, y = flip(x, y)
        # Apply rotation (p=0, so no change)
        x, y = rot(x, y)

        # Should only have flip applied
        assert torch.allclose(x, torch.flip(x_orig, dims=[-1]))
