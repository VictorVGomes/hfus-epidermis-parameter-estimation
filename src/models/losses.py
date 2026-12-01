"""Custom loss functions for image segmentation tasks.

This module provides various loss functions commonly used for medical image
segmentation, including Dice Loss, CrossEntropy Loss, and combined losses.

Author:
    Victor Vinicius Gomes (UNICAMP)
"""

from typing import Optional

import torch
from torch import Tensor, argmax, tensor
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice Loss for image segmentation.

    Dice Loss measures the overlap between predicted and ground truth masks.
    It is particularly effective for handling class imbalance, which is common
    in medical imaging where the region of interest (e.g., a lesion) is often
    smaller than the background.

    The Dice coefficient is defined as:
        Dice = 2 * |A ∩ B| / (|A| + |B|)

    Dice Loss is computed as: 1 - Dice

    Example:
        >>> loss_fn = DiceLoss(num_classes=3)
        >>> pred = torch.randn(2, 3, 64, 64)  # logits
        >>> target = torch.randint(0, 3, (2, 64, 64))  # class indices
        >>> loss = loss_fn(pred, target)
    """

    def __init__(self, num_classes: int, smooth: float = 1e-6) -> None:
        """Initialize DiceLoss.

        Args:
            num_classes: Number of segmentation classes.
            smooth: Smoothing factor to avoid division by zero.
        """
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute Dice Loss.

        Args:
            pred: Predicted logits of shape (B, C, H, W).
            target: Ground truth of shape (B, H, W) with class indices
                    or (B, C, H, W) with one-hot encoding.

        Returns:
            Dice loss value.
        """
        # If target is class indices, convert to one-hot
        if target.ndim == 3:
            target = F.one_hot(target, num_classes=self.num_classes).permute(
                0, 3, 1, 2
            )

        # Apply softmax to get probabilities
        pred_probs = F.softmax(pred, dim=1)

        # Compute per-class Dice coefficient
        dice_loss = 0.0
        for class_idx in range(self.num_classes):
            pred_class = pred_probs[:, class_idx, :, :]
            target_class = target[:, class_idx, :, :]

            # Intersection: element-wise product and sum
            intersection = (pred_class * target_class).sum()

            # Union: sum of both predictions and targets
            union = pred_class.sum() + target_class.sum()

            # Dice coefficient for this class
            dice_coeff = (2.0 * intersection + self.smooth) / (
                union + self.smooth
            )

            # Dice loss is 1 - Dice coefficient
            dice_loss += 1.0 - dice_coeff

        # Average over all classes
        dice_loss /= self.num_classes

        return dice_loss  # type: ignore[return-value]

    def __repr__(self) -> str:
        """Return string representation of the loss."""
        return f"DiceLoss(num_classes={self.num_classes})"


class CombinedLoss(nn.Module):
    """Combined Dice and CrossEntropy Loss for segmentation.

    This loss combines the strengths of both Dice Loss and CrossEntropy Loss:
    - CrossEntropy Loss provides pixel-wise classification supervision
    - Dice Loss handles class imbalance and measures overlap

    The combined loss is computed as:
        Loss = α * DiceLoss + (1 - α) * CrossEntropyLoss

    where α is a weighting factor (default: 0.5).

    Example:
        >>> loss_fn = CombinedLoss(num_classes=3, dice_weight=0.5)
        >>> pred = torch.randn(2, 3, 64, 64)
        >>> target = torch.randint(0, 3, (2, 64, 64))
        >>> loss = loss_fn(pred, target)
    """

    def __init__(
        self,
        num_classes: int,
        dice_weight: float = 0.5,
        ce_weight: Optional[Tensor] = None,
        smooth: float = 1e-6,
    ) -> None:
        """Initialize CombinedLoss.

        Args:
            num_classes: Number of segmentation classes.
            dice_weight: Weight for Dice Loss in the combination.
                        Must be in [0, 1]. Final loss = dice_weight * Dice + (1-dice_weight) * CE.
            ce_weight: Optional class weights for CrossEntropyLoss.
                       Should be a tensor of shape (num_classes,).
            smooth: Smoothing factor for Dice Loss.
        """
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.smooth = smooth

        # Initialize the component losses
        self.dice_loss = DiceLoss(num_classes=num_classes, smooth=smooth)
        self.ce_loss_fn = nn.CrossEntropyLoss(weight=ce_weight)

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute combined loss.

        Args:
            pred: Predicted logits of shape (B, C, H, W).
            target: Ground truth of shape (B, H, W) with class indices
                    or (B, C, H, W) with one-hot encoding.

        Returns:
            Combined loss value.
        """
        # Convert one-hot target to class indices if needed
        target_indices = target
        if target.ndim == 4:
            # One-hot encoded: convert to class indices
            target_indices = argmax(target, dim=1)

        # Compute Dice Loss (works with both formats)
        dice = self.dice_loss(pred, target)

        # Compute CrossEntropy Loss (requires class indices)
        ce = self.ce_loss_fn(pred, target_indices)

        # Combine losses
        combined = self.dice_weight * dice + (1.0 - self.dice_weight) * ce

        return combined

    def __repr__(self) -> str:
        """Return string representation of the loss."""
        return (
            f"CombinedLoss(num_classes={self.num_classes}, "
            f"dice_weight={self.dice_weight}, "
            f"ce_weight={'provided' if self.ce_weight is not None else 'None'})"
        )


class FocalLoss(nn.Module):
    """Focal Loss for class imbalance in segmentation.

    Focal Loss modifies CrossEntropy Loss to focus on hard examples by
    down-weighting the loss assigned to well-classified examples. It adds
    a modulating factor to the standard CrossEntropy Loss:

        FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    where:
        - p_t is the probability of the true class
        - γ is the focusing parameter (default: 2)
        - α_t is a class weight (optional)

    This loss is particularly effective when:
        - There is severe class imbalance
        - Many easy examples dominate the loss
        - Hard negative mining is needed

    Example:
        >>> loss_fn = FocalLoss(num_classes=3, gamma=2.0, alpha=None)
        >>> pred = torch.randn(2, 3, 64, 64)
        >>> target = torch.randint(0, 3, (2, 64, 64))
        >>> loss = loss_fn(pred, target)
    """

    def __init__(
        self,
        num_classes: int,
        gamma: float = 2.0,
        alpha: Optional[Tensor | list | tuple] = None,
        reduction: str = "mean",
    ) -> None:
        """Initialize FocalLoss.

        Args:
            num_classes: Number of segmentation classes.
            gamma: Focusing parameter. Higher values focus more on hard examples.
                   Typical values: 0.5 - 5.0
            alpha: Optional class balancing factor. Can be:
                   - A tensor of shape (num_classes,) for class weights
                   - A float to apply same weight to all classes
                   - None for no weighting
            reduction: Reduction method ('mean', 'sum', 'none').
        """
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

        if alpha is not None:
            if isinstance(alpha, float):
                self.alpha = tensor([alpha] * num_classes)
            elif isinstance(alpha, (list, tuple)):
                self.alpha = tensor(list(alpha))
            elif not isinstance(alpha, Tensor):
                self.alpha = tensor(alpha)
            # Ensure it's a proper Tensor, not ListConfig
            if not isinstance(self.alpha, Tensor):
                self.alpha = tensor(self.alpha)

        self.ce_loss_fn = nn.CrossEntropyLoss(
            weight=self.alpha if isinstance(self.alpha, Tensor) else None,
            reduction="none",
        )

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute Focal Loss.

        Args:
            pred: Predicted logits of shape (B, C, H, W).
            target: Ground truth of shape (B, H, W) with class indices
                    or (B, C, H, W) with one-hot encoding.

        Returns:
            Focal loss value.
        """
        # Handle one-hot encoded target - convert to class indices
        if target.ndim == 4:
            # One-hot encoded: convert to class indices
            target = argmax(target, dim=1)

        # Ensure target is long (int64) for gather operation
        target = target.long()

        # Compute cross-entropy loss per pixel
        ce = self.ce_loss_fn(pred, target)  # (B, H, W)

        # Get probability of the true class
        pred = F.softmax(pred, dim=1)  # (B, C, H, W)
        target_expanded = target.unsqueeze(1)  # (B, 1, H, W)
        p_t = pred.gather(1, target_expanded).squeeze(1)  # (B, H, W)

        # Compute modulating factor (1 - p_t)^gamma
        modulating_factor = (1.0 - p_t) ** self.gamma

        # Compute focal loss
        focal_loss = modulating_factor * ce

        # Apply alpha weighting if provided
        if self.alpha is not None:
            # Ensure alpha is on the same device as target
            alpha = self.alpha.to(target.device)  # type: ignore[union-attr]
            alpha_t = alpha[target]  # (B, H, W)
            focal_loss = alpha_t * focal_loss

        # Reduction
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss

    def __repr__(self) -> str:
        """Return string representation of the loss."""
        return (
            f"FocalLoss(num_classes={self.num_classes}, "
            f"gamma={self.gamma}, "
            f"alpha={'provided' if self.alpha is not None else 'None'}, "
            f"reduction='{self.reduction}')"
        )


class DiceFocalLoss(nn.Module):
    """Combined Dice and Focal Loss for segmentation.

    This loss combines the strengths of both Dice Loss and Focal Loss:
    - Dice Loss handles class imbalance and measures overlap
    - Focal Loss focuses on hard examples and handles severe class imbalance

    The combined loss is computed as:
        Loss = 20 * FocalLoss + DiceLoss

    This formulation emphasizes focal loss while still benefiting from dice loss's
    overlap-based optimization.

    Example:
        >>> loss_fn = DiceFocalLoss(num_classes=3, focal_gamma=2.0)
        >>> pred = torch.randn(2, 3, 64, 64)
        >>> target = torch.randint(0, 3, (2, 64, 64))
        >>> loss = loss_fn(pred, target)
    """

    def __init__(
        self,
        num_classes: int = 3,
        weighting_factor: float = 20,
        focal_gamma: float = 2.0,
        focal_alpha: Optional[Tensor] = None,
        focal_reduction: str = "mean",
        dice_smooth: float = 1e-6,
    ) -> None:
        """Initialize DiceFocalLoss.

        Args:
            num_classes: Number of segmentation classes. Defaults to 3.
            focal_gamma: Focusing parameter for Focal Loss. Higher values focus
                        more on hard examples. Typical values: 0.5 - 5.0
            focal_alpha: Optional class balancing factor for Focal Loss.
                        Can be a tensor of shape (num_classes,) or a float.
            focal_reduction: Reduction method for Focal Loss ('mean', 'sum', 'none').
            dice_smooth: Smoothing factor for Dice Loss.
        """
        super().__init__()
        self.num_classes = num_classes
        self.weighting_factor = weighting_factor
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha
        self.focal_reduction = focal_reduction
        self.dice_smooth = dice_smooth

        # Initialize the component losses
        self.focal_loss = FocalLoss(
            num_classes=num_classes,
            gamma=focal_gamma,
            alpha=focal_alpha,
            reduction=focal_reduction,
        )
        self.dice_loss = DiceLoss(num_classes=num_classes, smooth=dice_smooth)

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute combined Dice + Focal Loss.

        Args:
            pred: Predicted logits of shape (B, C, H, W).
            target: Ground truth of shape (B, H, W) with class indices
                    or (B, C, H, W) with one-hot encoding.

        Returns:
            Combined loss value: weighting_factor * FocalLoss + DiceLoss
        """
        # Compute Focal Loss
        focal = self.focal_loss(pred, target)

        # Compute Dice Loss
        dice = self.dice_loss(pred, target)

        # Combine losses: focal * weighting_factor + dice
        combined_loss = focal * self.weighting_factor + dice

        return combined_loss

    def __repr__(self) -> str:
        """Return string representation of the loss."""
        return (
            f"DiceFocalLoss(num_classes={self.num_classes}, "
            f"Weighting Factor={self.weighting_factor}, "
            f"focal_gamma={self.focal_gamma}, "
            f"focal_alpha={'provided' if self.focal_alpha is not None else 'None'})"
        )


class TverskyLoss(nn.Module):
    """Tversky Loss for imbalanced segmentation.

    Tversky Loss is a generalization of Dice Loss that allows different
    weighting of false positives and false negatives. It's defined as:

        Tversky = TP / (TP + α*FN + β*FP)

    where:
        - TP: True Positives
        - FP: False Positives
        - FN: False Negatives
        - α, β are weights controlling the trade-off

    Common settings:
        - α=β=0.5: Dice Loss
        - α=0.7: Emphasize false negatives (recall-oriented)
        - α=0.3: Emphasize false positives (precision-oriented)

    Example:
        >>> loss_fn = TverskyLoss(num_classes=3, alpha=0.7, beta=0.3)
        >>> pred = torch.randn(2, 3, 64, 64)
        >>> target = torch.randint(0, 3, (2, 64, 64))
        >>> loss = loss_fn(pred, target)
    """

    def __init__(
        self,
        num_classes: int,
        alpha: float = 0.5,
        beta: float = 0.5,
        smooth: float = 1e-6,
    ) -> None:
        """Initialize TverskyLoss.

        Args:
            num_classes: Number of segmentation classes.
            alpha: Weight for false negatives. Higher values penalize false negatives more.
            beta: Weight for false positives. Higher values penalize false positives more.
            smooth: Smoothing factor to avoid division by zero.
        """
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute Tversky Loss.

        Args:
            pred: Predicted logits of shape (B, C, H, W).
            target: Ground truth of shape (B, H, W) with class indices
                    or (B, C, H, W) with one-hot encoding.

        Returns:
            Tversky loss value.
        """
        # If target is class indices, convert to one-hot
        if target.ndim == 3:
            target = F.one_hot(target, num_classes=self.num_classes).permute(
                0, 3, 1, 2
            )

        # Apply softmax to get probabilities
        pred_probs = F.softmax(pred, dim=1)

        # Compute per-class Tversky coefficient
        tversky_loss = 0.0
        for class_idx in range(self.num_classes):
            pred_class = pred_probs[:, class_idx, :, :]
            target_class = target[:, class_idx, :, :]

            # True positives, false positives, false negatives
            tp = (pred_class * target_class).sum()
            fp = ((1 - target_class) * pred_class).sum()
            fn = (target_class * (1 - pred_class)).sum()

            # Tversky coefficient
            tversky = (tp + self.smooth) / (
                tp + self.alpha * fn + self.beta * fp + self.smooth
            )

            # Tversky loss is 1 - Tversky coefficient
            tversky_loss += 1.0 - tversky

        # Average over all classes
        tversky_loss /= self.num_classes

        return tversky_loss  # type: ignore[return-value]

    def __repr__(self) -> str:
        """Return string representation of the loss."""
        return (
            f"TverskyLoss(num_classes={self.num_classes}, "
            f"alpha={self.alpha}, beta={self.beta})"
        )


class JaccardLoss(nn.Module):
    """Jaccard (IoU) Loss for image segmentation.

    Directly minimises 1 − IoU, making the training objective identical to
    the evaluation metric.  Unlike Dice Loss the denominator is
    ``TP + FP + FN`` (union) rather than ``2·TP + FP + FN``, so false
    positives and false negatives are penalised equally and more harshly.

    Jaccard Loss = 1 − TP / (TP + FP + FN)

    Example:
        >>> loss_fn = JaccardLoss(num_classes=3)
        >>> pred = torch.randn(2, 3, 64, 64)
        >>> target = torch.randint(0, 3, (2, 64, 64))
        >>> loss = loss_fn(pred, target)
    """

    def __init__(self, num_classes: int, smooth: float = 1e-6) -> None:
        """Initialise JaccardLoss.

        Args:
            num_classes: Number of segmentation classes.
            smooth: Laplace smoothing to avoid division by zero.
        """
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute Jaccard Loss.

        Args:
            pred: Predicted logits of shape (B, C, H, W).
            target: Ground truth of shape (B, H, W) with class indices
                    or (B, C, H, W) with one-hot encoding.

        Returns:
            Jaccard loss value (scalar).
        """
        if target.ndim == 3:
            target = F.one_hot(
                target.long(), num_classes=self.num_classes
            ).permute(0, 3, 1, 2)

        pred_probs = F.softmax(pred, dim=1)

        jaccard_loss = 0.0
        for c in range(self.num_classes):
            p = pred_probs[:, c]
            t = target[:, c].float()
            tp = (p * t).sum()
            fp = ((1.0 - t) * p).sum()
            fn = (t * (1.0 - p)).sum()
            jaccard = (tp + self.smooth) / (tp + fp + fn + self.smooth)
            jaccard_loss += 1.0 - jaccard

        return jaccard_loss / self.num_classes  # type: ignore[return-value]

    def __repr__(self) -> str:
        return f"JaccardLoss(num_classes={self.num_classes})"


class AsymmetricUnifiedFocalLoss(nn.Module):
    """Asymmetric Unified Focal Loss for highly imbalanced segmentation.

    Combines an asymmetric variant of Focal Loss with Focal Tversky Loss,
    using separate focusing parameters for foreground and background classes.
    This allows the model to prioritise recall on minority classes (lesions)
    while remaining robust to easy background pixels.

    Based on:
        Yeung et al., "Unified Focal Loss: Generalising Dice and Cross
        Entropy-based Losses to Handle Class Imbalanced Medical Image
        Segmentation", CMPB 2022.

    Loss = λ · AsymmetricFocalLoss + (1 − λ) · AsymmetricFocalTverskyLoss

    Args:
        num_classes: Number of segmentation classes.
        weight: Trade-off λ between the two terms (default 0.5).
        delta: Tversky δ — weight on false negatives (recall bias, default 0.6).
        gamma_focal: Focusing parameter for the focal term.
        gamma_tversky: Focusing parameter for the Tversky term.

    Example:
        >>> loss_fn = AsymmetricUnifiedFocalLoss(num_classes=3)
        >>> loss = loss_fn(pred, target)
    """

    def __init__(
        self,
        num_classes: int,
        weight: float = 0.5,
        delta: float = 0.6,
        gamma_focal: float = 0.5,
        gamma_tversky: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.weight = weight
        self.delta = delta
        self.gamma_focal = gamma_focal
        self.gamma_tversky = gamma_tversky

    def _asymmetric_focal_loss(
        self, pred_probs: Tensor, target_oh: Tensor
    ) -> Tensor:
        """Asymmetric focal cross-entropy component."""
        eps = 1e-7
        # Only penalise foreground classes with focal term; background uses CE
        loss = 0.0
        for c in range(self.num_classes):
            p = pred_probs[:, c].clamp(eps, 1 - eps)
            t = target_oh[:, c].float()
            ce = -t * torch.log(p)
            if c == 0:  # background: plain CE
                loss += ce.mean()  # type: ignore[assignment]
            else:  # foreground: asymmetric focal
                focal_weight = (1 - p) ** self.gamma_focal
                loss += (focal_weight * ce).mean()
        return loss / self.num_classes  # type: ignore[return-value]

    def _asymmetric_focal_tversky_loss(
        self, pred_probs: Tensor, target_oh: Tensor
    ) -> Tensor:
        """Asymmetric focal Tversky component."""
        eps = 1e-7
        loss = 0.0
        for c in range(self.num_classes):
            p = pred_probs[:, c]
            t = target_oh[:, c].float()
            tp = (p * t).sum()
            fp = ((1 - t) * p).sum()
            fn = (t * (1 - p)).sum()
            tversky = (tp + eps) / (
                tp + self.delta * fn + (1 - self.delta) * fp + eps
            )
            if c == 0:
                loss += 1 - tversky
            else:
                loss += (1 - tversky) ** self.gamma_tversky
        return loss / self.num_classes  # type: ignore[return-value]

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute Asymmetric Unified Focal Loss.

        Args:
            pred: Logits of shape (B, C, H, W).
            target: Class indices (B, H, W) or one-hot (B, C, H, W).

        Returns:
            Scalar loss tensor.
        """
        if target.ndim == 3:
            target_oh = F.one_hot(
                target.long(), num_classes=self.num_classes
            ).permute(0, 3, 1, 2)
        else:
            target_oh = target

        pred_probs = F.softmax(pred, dim=1)
        afl = self._asymmetric_focal_loss(pred_probs, target_oh)
        aftl = self._asymmetric_focal_tversky_loss(pred_probs, target_oh)
        return self.weight * afl + (1 - self.weight) * aftl

    def __repr__(self) -> str:
        return (
            f"AsymmetricUnifiedFocalLoss(num_classes={self.num_classes}, "
            f"weight={self.weight}, delta={self.delta})"
        )


def get_loss_fn(
    loss_name: str,
    num_classes: int,
    **kwargs,
) -> nn.Module:
    """Factory function to get a loss function by name.

    Args:
        loss_name: Name of the loss function ('dice', 'combined', 'focal', 'tversky').
        num_classes: Number of segmentation classes.
        **kwargs: Additional arguments for the loss function.

    Returns:
        An instance of the requested loss function.

    Raises:
        ValueError: If loss_name is not recognized.

    Example:
        >>> loss_fn = get_loss_fn('combined', num_classes=3, dice_weight=0.5)
        >>> loss = loss_fn(pred, target)
    """
    loss_name = loss_name.lower()

    # Dictionary mapping loss names to their corresponding classes
    _LOSS_REGISTRY = {
        "dice": DiceLoss,
        "combined": CombinedLoss,
        "focal": FocalLoss,
        "dicefocal": DiceFocalLoss,
        "tversky": TverskyLoss,
        "crossentropy": nn.CrossEntropyLoss,
        "asymmetric_unified_focal": AsymmetricUnifiedFocalLoss,
        "jaccard": JaccardLoss,
    }

    if "ce_weight" in kwargs:
        kwargs["ce_weight"] = Tensor(kwargs["ce_weight"])

    if loss_name not in _LOSS_REGISTRY:
        available = list(_LOSS_REGISTRY.keys())
        raise ValueError(
            f"Unknown loss function: {loss_name}. "
            f"Available options: {', '.join(available)}"
        )

    loss_class = _LOSS_REGISTRY[loss_name]

    # CrossEntropyLoss doesn't require num_classes
    if loss_name == "crossentropy":
        return loss_class(**kwargs)

    return loss_class(num_classes=num_classes, **kwargs)
