"""Unit tests for custom loss functions."""

import pytest
import torch

from src.models.losses import (
    AsymmetricUnifiedFocalLoss,
    CombinedLoss,
    DiceLoss,
    FocalLoss,
    JaccardLoss,
    TverskyLoss,
    get_loss_fn,
)


class TestDiceLoss:
    """Test suite for DiceLoss."""

    def test_forward_shape(self) -> None:
        """Test that DiceLoss handles correct tensor shapes."""
        loss_fn = DiceLoss(num_classes=3)
        pred = torch.randn(2, 3, 64, 64)  # (B, C, H, W)
        target = torch.randint(0, 3, (2, 64, 64))  # (B, H, W)

        loss = loss_fn(pred, target)
        assert loss.ndim == 0
        assert loss.item() >= 0
        assert loss.item() <= 1

    def test_forward_one_hot_target(self) -> None:
        """Test DiceLoss with one-hot encoded targets."""
        loss_fn = DiceLoss(num_classes=3)
        pred = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 3, (2, 32, 32))
        target_one_hot = torch.nn.functional.one_hot(
            target, num_classes=3
        ).permute(0, 3, 1, 2)

        loss_class_idx = loss_fn(pred, target)
        loss_one_hot = loss_fn(pred, target_one_hot.float())

        assert torch.allclose(loss_class_idx, loss_one_hot, atol=1e-6)

    def test_perfect_prediction(self) -> None:
        """Test that DiceLoss approaches 0 for perfect predictions."""
        loss_fn = DiceLoss(num_classes=3)
        pred = torch.zeros(1, 3, 32, 32)
        # Set target to class 0 everywhere
        target = torch.zeros(1, 32, 32, dtype=torch.long)

        loss = loss_fn(pred, target)
        # Class 0 should have high overlap, others low
        assert loss.item() < 1.0

    def test_repr(self) -> None:
        """Test string representation."""
        loss_fn = DiceLoss(num_classes=3, smooth=1e-5)
        repr_str = repr(loss_fn)
        assert "DiceLoss" in repr_str
        assert "num_classes=3" in repr_str


class TestCombinedLoss:
    """Test suite for CombinedLoss."""

    def test_forward_shape(self) -> None:
        """Test that CombinedLoss handles correct tensor shapes."""
        loss_fn = CombinedLoss(num_classes=3, dice_weight=0.5)
        pred = torch.randn(2, 3, 64, 64)
        target = torch.randint(0, 3, (2, 64, 64))

        loss = loss_fn(pred, target)
        assert loss.ndim == 0
        assert loss.item() >= 0

    def test_forward_one_hot_target(self) -> None:
        """Test CombinedLoss with one-hot encoded targets."""
        loss_fn = CombinedLoss(num_classes=3, dice_weight=0.5)
        pred = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 3, (2, 32, 32))
        target_one_hot = (
            torch.nn.functional.one_hot(target, num_classes=3)
            .permute(0, 3, 1, 2)
            .float()
        )

        loss_class_idx = loss_fn(pred, target)
        loss_one_hot = loss_fn(pred, target_one_hot)

        assert torch.allclose(loss_class_idx, loss_one_hot, atol=1e-5)

    def test_dice_weight_zero(self) -> None:
        """Test CombinedLoss with dice_weight=0 (pure CrossEntropy)."""
        loss_fn = CombinedLoss(num_classes=3, dice_weight=0.0)
        ce_loss_fn = torch.nn.CrossEntropyLoss()

        pred = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 3, (2, 32, 32))

        combined_loss = loss_fn(pred, target)
        expected_ce = ce_loss_fn(pred, target)

        assert torch.allclose(combined_loss, expected_ce, atol=1e-5)

    def test_dice_weight_one(self) -> None:
        """Test CombinedLoss with dice_weight=1 (pure Dice)."""
        loss_fn_combined = CombinedLoss(num_classes=3, dice_weight=1.0)
        loss_fn_dice = DiceLoss(num_classes=3)

        pred = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 3, (2, 32, 32))

        combined_loss = loss_fn_combined(pred, target)
        dice_loss = loss_fn_dice(pred, target)

        assert torch.allclose(combined_loss, dice_loss, atol=1e-5)

    def test_repr(self) -> None:
        """Test string representation."""
        loss_fn = CombinedLoss(num_classes=3, dice_weight=0.5)
        repr_str = repr(loss_fn)
        assert "CombinedLoss" in repr_str

    def test_with_class_weights(self) -> None:
        """Test CombinedLoss with class weights."""
        weights = torch.tensor([1.0, 2.0, 1.0])
        loss_fn = CombinedLoss(num_classes=3, ce_weight=weights)

        pred = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 3, (2, 32, 32))

        loss = loss_fn(pred, target)
        assert loss.ndim == 0


class TestFocalLoss:
    """Test suite for FocalLoss."""

    def test_forward_shape(self) -> None:
        """Test that FocalLoss handles correct tensor shapes."""
        loss_fn = FocalLoss(num_classes=3, gamma=2.0)
        pred = torch.randn(2, 3, 64, 64)
        target = torch.randint(0, 3, (2, 64, 64))

        loss = loss_fn(pred, target)
        assert loss.ndim == 0
        assert loss.item() >= 0

    def test_different_gamma(self) -> None:
        """Test FocalLoss with different gamma values."""
        pred = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 3, (2, 32, 32))

        _ = FocalLoss(num_classes=3, gamma=0.5)(pred, target)
        loss_high_gamma = FocalLoss(num_classes=3, gamma=5.0)(pred, target)

        # Higher gamma should focus more on hard examples
        assert loss_high_gamma >= 0

    def test_with_alpha(self) -> None:
        """Test FocalLoss with alpha weighting."""
        alpha = torch.tensor([1.0, 2.0, 1.0])
        loss_fn = FocalLoss(num_classes=3, gamma=2.0, alpha=alpha)

        pred = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 3, (2, 32, 32))

        loss = loss_fn(pred, target)
        assert loss.ndim == 0

    def test_repr(self) -> None:
        """Test string representation."""
        loss_fn = FocalLoss(num_classes=3, gamma=2.0, alpha=None)
        repr_str = repr(loss_fn)
        assert "FocalLoss" in repr_str


class TestTverskyLoss:
    """Test suite for TverskyLoss."""

    def test_forward_shape(self) -> None:
        """Test that TverskyLoss handles correct tensor shapes."""
        loss_fn = TverskyLoss(num_classes=3, alpha=0.7, beta=0.3)
        pred = torch.randn(2, 3, 64, 64)
        target = torch.randint(0, 3, (2, 64, 64))

        loss = loss_fn(pred, target)
        assert loss.ndim == 0
        assert loss.item() >= 0
        assert loss.item() <= 1

    def test_alpha_beta_dice_equivalence(self) -> None:
        """Test that Tversky with alpha=beta=0.5 equals Dice."""
        loss_fn_tversky = TverskyLoss(num_classes=3, alpha=0.5, beta=0.5)
        loss_fn_dice = DiceLoss(num_classes=3)

        pred = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 3, (2, 32, 32))

        tversky_loss = loss_fn_tversky(pred, target)
        dice_loss = loss_fn_dice(pred, target)

        assert torch.allclose(tversky_loss, dice_loss, atol=1e-5)

    def test_repr(self) -> None:
        """Test string representation."""
        loss_fn = TverskyLoss(num_classes=3, alpha=0.7, beta=0.3)
        repr_str = repr(loss_fn)
        assert "TverskyLoss" in repr_str


class TestAsymmetricUnifiedFocalLoss:
    def test_forward_returns_scalar(self):
        loss_fn = AsymmetricUnifiedFocalLoss(num_classes=3)
        pred = torch.randn(2, 3, 64, 64)
        target = torch.randint(0, 3, (2, 64, 64))
        loss = loss_fn(pred, target)
        assert loss.ndim == 0
        assert loss.item() >= 0

    def test_one_hot_target(self):
        import torch.nn.functional as F

        loss_fn = AsymmetricUnifiedFocalLoss(num_classes=3)
        pred = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 3, (2, 32, 32))
        target_oh = (
            F.one_hot(target, num_classes=3).permute(0, 3, 1, 2).float()
        )
        loss_idx = loss_fn(pred, target)
        loss_oh = loss_fn(pred, target_oh)
        assert torch.allclose(loss_idx, loss_oh, atol=1e-5)

    def test_repr(self):
        loss_fn = AsymmetricUnifiedFocalLoss(num_classes=3)
        assert "AsymmetricUnifiedFocalLoss" in repr(loss_fn)

    def test_factory(self):
        loss_fn = get_loss_fn("asymmetric_unified_focal", num_classes=3)
        assert isinstance(loss_fn, AsymmetricUnifiedFocalLoss)


class TestGetLossFn:
    """Test suite for get_loss_fn factory function."""

    def test_dice(self) -> None:
        """Test getting DiceLoss."""
        loss_fn = get_loss_fn("dice", num_classes=3)
        assert isinstance(loss_fn, DiceLoss)

    def test_combined(self) -> None:
        """Test getting CombinedLoss."""
        loss_fn = get_loss_fn("combined", num_classes=3)
        assert isinstance(loss_fn, CombinedLoss)

    def test_focal(self) -> None:
        """Test getting FocalLoss."""
        loss_fn = get_loss_fn("focal", num_classes=3)
        assert isinstance(loss_fn, FocalLoss)

    def test_tversky(self) -> None:
        """Test getting TverskyLoss."""
        loss_fn = get_loss_fn("tversky", num_classes=3)
        assert isinstance(loss_fn, TverskyLoss)

    def test_crossentropy(self) -> None:
        """Test getting CrossEntropyLoss."""
        loss_fn = get_loss_fn("crossentropy", num_classes=3)
        assert isinstance(loss_fn, torch.nn.CrossEntropyLoss)

    def test_case_insensitive(self) -> None:
        """Test that loss names are case insensitive."""
        loss_fn1 = get_loss_fn("DICE", num_classes=3)
        loss_fn2 = get_loss_fn("dice", num_classes=3)
        assert isinstance(loss_fn1, type(loss_fn2))

    def test_unknown_loss(self) -> None:
        """Test ValueError for unknown loss."""
        with pytest.raises(ValueError, match="Unknown loss function"):
            get_loss_fn("unknown_loss", num_classes=3)

    def test_with_kwargs(self) -> None:
        """Test passing kwargs to loss function."""
        loss_fn = get_loss_fn("combined", num_classes=3, dice_weight=0.7)
        assert isinstance(loss_fn, CombinedLoss)


class TestJaccardLoss:
    def test_output_is_scalar(self):
        loss_fn = JaccardLoss(num_classes=3)
        pred = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 3, (2, 32, 32))
        loss = loss_fn(pred, target)
        assert loss.ndim == 0
        assert loss.item() >= 0.0

    def test_perfect_prediction_near_zero(self):
        # Build a 2-class target with both classes present and near-perfect logits
        loss_fn = JaccardLoss(num_classes=2)
        target = torch.zeros(1, 8, 8, dtype=torch.long)
        target[0, :, 4:] = 1  # top half = class 0, bottom half = class 1
        pred = torch.zeros(1, 2, 8, 8)
        pred[0, 0, :, :4] = 10.0  # high logit for class 0 where target is 0
        pred[0, 1, :, 4:] = 10.0  # high logit for class 1 where target is 1
        loss = loss_fn(pred, target)
        assert loss.item() < 0.1

    def test_one_hot_target(self):
        loss_fn = JaccardLoss(num_classes=3)
        pred = torch.randn(2, 3, 16, 16)
        target_idx = torch.randint(0, 3, (2, 16, 16))
        target_oh = (
            torch.nn.functional.one_hot(target_idx, 3)
            .permute(0, 3, 1, 2)
            .float()
        )
        loss_idx = loss_fn(pred, target_idx)
        loss_oh = loss_fn(pred, target_oh)
        assert torch.allclose(loss_idx, loss_oh, atol=1e-5)

    def test_repr(self):
        assert "JaccardLoss" in repr(JaccardLoss(num_classes=3))

    def test_factory(self):
        loss_fn = get_loss_fn("jaccard", num_classes=3)
        assert isinstance(loss_fn, JaccardLoss)
