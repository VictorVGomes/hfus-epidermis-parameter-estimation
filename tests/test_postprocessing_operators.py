"""Unit tests for src/models/postprocessing.py operators.

Covers the classes that were previously untested:
  ConnectedComponentAnalysis, MorphologicalOperations, GaussianSmoothing,
  BoundaryRefinement, MultiClassCCA
and the standalone convenience functions.
"""

import pytest
import torch
from torch import Tensor

from src.models.postprocessing import (
    BoundaryRefinement,
    ConnectedComponentAnalysis,
    GaussianSmoothing,
    MorphologicalOperations,
    MultiClassCCA,
    apply_cca_postprocessing,
    apply_morphological_operation,
    refine_boundaries,
    smooth_predictions,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _block_mask(
    B: int, C: int, H: int, W: int, c: int, r0: int, r1: int, c0: int, c1: int
) -> Tensor:
    """One-hot (B,C,H,W) with a filled rectangle on channel *c*."""
    mask = torch.zeros(B, C, H, W)
    mask[:, c, r0:r1, c0:c1] = 1.0
    return mask


def _class_index_mask(B: int, H: int, W: int) -> Tensor:
    """(B,H,W) class-index tensor, class 1 in the centre."""
    t = torch.zeros(B, H, W, dtype=torch.long)
    t[:, H // 4 : 3 * H // 4, W // 4 : 3 * W // 4] = 1
    return t


# ---------------------------------------------------------------------------
# ConnectedComponentAnalysis
# ---------------------------------------------------------------------------


class TestConnectedComponentAnalysis:
    def test_output_shape_unchanged(self):
        cca = ConnectedComponentAnalysis(min_size=1)
        mask = _block_mask(1, 3, 32, 32, c=1, r0=8, r1=24, c0=8, c1=24)
        out = cca.apply(mask)
        assert out.shape == mask.shape

    def test_removes_small_blobs(self):
        """Blobs smaller than min_size should be zeroed out."""
        cca = ConnectedComponentAnalysis(min_size=100)
        mask = torch.zeros(1, 2, 32, 32)
        # Large blob
        mask[0, 1, 2:20, 2:20] = 1.0
        # Tiny blob (2×2 = 4 px)
        mask[0, 1, 28:30, 28:30] = 1.0
        out = cca.apply(mask)
        # Tiny blob region should be zeroed
        assert out[0, 1, 28:30, 28:30].sum() == 0.0
        # Large blob should survive
        assert out[0, 1, 2:20, 2:20].sum() > 0.0

    def test_keep_largest_removes_smaller(self):
        cca = ConnectedComponentAnalysis(keep_largest=True)
        mask = torch.zeros(1, 2, 32, 32)
        # Large blob (20×20)
        mask[0, 1, 0:20, 0:20] = 1.0
        # Small blob (4×4)
        mask[0, 1, 26:30, 26:30] = 1.0
        out = cca.apply(mask)
        # Small blob should be removed
        assert out[0, 1, 26:30, 26:30].sum() == 0.0

    def test_empty_mask_unchanged(self):
        cca = ConnectedComponentAnalysis(min_size=10)
        mask = torch.zeros(1, 2, 16, 16)
        out = cca.apply(mask)
        assert out.sum() == 0.0

    def test_connectivity_2_accepted(self):
        cca = ConnectedComponentAnalysis(min_size=1, connectivity=2)
        mask = _block_mask(2, 3, 16, 16, c=1, r0=4, r1=12, c0=4, c1=12)
        out = cca.apply(mask)
        assert out.shape == mask.shape

    def test_repr(self):
        cca = ConnectedComponentAnalysis(min_size=50, keep_largest=False)
        assert "ConnectedComponentAnalysis" in repr(cca)
        assert "50" in repr(cca)

    def test_get_component_info_returns_list(self):
        cca = ConnectedComponentAnalysis()
        mask = _block_mask(1, 2, 16, 16, c=1, r0=4, r1=12, c0=4, c1=12)
        info = cca.get_component_info(mask)
        assert isinstance(info, list)
        assert "num_components" in info[0]
        assert "component_sizes" in info[0]

    def test_convenience_function_apply_cca(self):
        mask = _block_mask(1, 2, 16, 16, c=1, r0=4, r1=12, c0=4, c1=12)
        out = apply_cca_postprocessing(mask, min_size=1)
        assert out.shape == mask.shape


# ---------------------------------------------------------------------------
# MorphologicalOperations
# ---------------------------------------------------------------------------


class TestMorphologicalOperations:
    @pytest.mark.parametrize(
        "operation",
        [
            "dilation",
            "erosion",
            "opening",
            "closing",
            "morphological_gradient",
        ],
    )
    def test_output_shape_unchanged(self, operation):
        morph = MorphologicalOperations(operation=operation, kernel_size=3)
        mask = _block_mask(1, 2, 32, 32, c=1, r0=8, r1=24, c0=8, c1=24)
        out = morph.apply(mask)
        assert out.shape == mask.shape

    def test_dilation_expands_region(self):
        morph = MorphologicalOperations(operation="dilation", kernel_size=5)
        mask = torch.zeros(1, 2, 32, 32)
        mask[0, 1, 14:18, 14:18] = 1.0  # 4×4 block
        out = morph.apply(mask)
        # Dilation grows the region — more pixels set to 1
        assert out[0, 1].sum() > mask[0, 1].sum()

    def test_erosion_shrinks_region(self):
        morph = MorphologicalOperations(operation="erosion", kernel_size=3)
        mask = _block_mask(1, 2, 32, 32, c=1, r0=4, r1=28, c0=4, c1=28)
        out = morph.apply(mask)
        assert out[0, 1].sum() < mask[0, 1].sum()

    def test_closing_fills_small_holes(self):
        morph = MorphologicalOperations(operation="closing", kernel_size=5)
        mask = torch.zeros(1, 2, 32, 32)
        mask[0, 1, 5:27, 5:27] = 1.0
        # Punch a tiny hole
        mask[0, 1, 13:15, 13:15] = 0.0
        out = morph.apply(mask)
        # Closing should restore the hole
        assert out[0, 1, 13:15, 13:15].sum() > 0.0

    def test_invalid_operation_raises(self):
        with pytest.raises(ValueError, match="Unknown operation"):
            MorphologicalOperations(operation="invalid_op")

    def test_repr(self):
        morph = MorphologicalOperations(operation="closing", kernel_size=3)
        assert "MorphologicalOperations" in repr(morph)
        assert "closing" in repr(morph)

    def test_convenience_function(self):
        mask = _block_mask(1, 2, 16, 16, c=1, r0=4, r1=12, c0=4, c1=12)
        out = apply_morphological_operation(
            mask, operation="erosion", kernel_size=3
        )
        assert out.shape == mask.shape


# ---------------------------------------------------------------------------
# GaussianSmoothing
# ---------------------------------------------------------------------------


class TestGaussianSmoothing:
    def test_output_shape_unchanged(self):
        smoother = GaussianSmoothing(sigma=1.0)
        preds = torch.rand(2, 3, 32, 32)
        out = smoother.apply(preds)
        assert out.shape == preds.shape

    def test_smoothing_reduces_variance(self):
        """Smoothed tensor should have lower per-channel variance than the input."""
        smoother = GaussianSmoothing(sigma=2.0)
        preds = torch.rand(1, 3, 64, 64)
        out = smoother.apply(preds)
        assert out.var() < preds.var()

    def test_uniform_input_unchanged(self):
        """A uniform tensor should remain unchanged after Gaussian smoothing."""
        smoother = GaussianSmoothing(sigma=1.0)
        preds = torch.ones(1, 3, 16, 16) * 0.5
        out = smoother.apply(preds)
        assert torch.allclose(out, preds, atol=1e-5)

    def test_large_sigma(self):
        smoother = GaussianSmoothing(sigma=5.0)
        preds = torch.rand(1, 2, 32, 32)
        out = smoother.apply(preds)
        assert out.shape == preds.shape

    def test_repr(self):
        smoother = GaussianSmoothing(sigma=1.5)
        assert "GaussianSmoothing" in repr(smoother)
        assert "1.5" in repr(smoother)

    def test_convenience_function(self):
        preds = torch.rand(1, 3, 16, 16)
        out = smooth_predictions(preds, sigma=1.0)
        assert out.shape == preds.shape


# ---------------------------------------------------------------------------
# BoundaryRefinement
# ---------------------------------------------------------------------------


class TestBoundaryRefinement:
    def test_output_shape_unchanged(self):
        refinement = BoundaryRefinement(iterations=1, boundary_width=1)
        mask = _block_mask(1, 3, 32, 32, c=1, r0=8, r1=24, c0=8, c1=24)
        out = refinement.apply(mask)
        assert out.shape == mask.shape

    def test_foreground_region_grows_or_stays(self):
        """Refinement expands boundaries, so foreground area should not shrink."""
        refinement = BoundaryRefinement(iterations=1, boundary_width=2)
        mask = _block_mask(1, 2, 32, 32, c=1, r0=10, r1=22, c0=10, c1=22)
        out = refinement.apply(mask)
        assert out[0, 1].sum() >= mask[0, 1].sum()

    def test_multiple_iterations(self):
        refinement = BoundaryRefinement(iterations=3, boundary_width=1)
        mask = _block_mask(1, 2, 32, 32, c=1, r0=10, r1=22, c0=10, c1=22)
        out = refinement.apply(mask)
        assert out.shape == mask.shape

    def test_repr(self):
        r = BoundaryRefinement(iterations=2, boundary_width=3)
        assert "BoundaryRefinement" in repr(r)

    def test_convenience_function(self):
        mask = _block_mask(1, 2, 16, 16, c=1, r0=4, r1=12, c0=4, c1=12)
        out = refine_boundaries(mask, iterations=1, boundary_width=1)
        assert out.shape == mask.shape


# ---------------------------------------------------------------------------
# MultiClassCCA
# ---------------------------------------------------------------------------


class TestMultiClassCCA:
    def test_output_shape_unchanged(self):
        cca = MultiClassCCA(class_configs={1: {"min_size": 1}})
        mask = _block_mask(1, 3, 32, 32, c=1, r0=8, r1=24, c0=8, c1=24)
        out = cca.apply(mask)
        assert out.shape == mask.shape

    def test_only_configured_classes_processed(self):
        """Class 2 is not in class_configs, so its channel should remain zero."""
        cca = MultiClassCCA(class_configs={1: {"min_size": 1}})
        mask = _block_mask(1, 3, 32, 32, c=1, r0=8, r1=24, c0=8, c1=24)
        # channel 2 is all zeros
        out = cca.apply(mask)
        assert out[0, 2].sum() == 0.0

    def test_removes_small_components_per_class(self):
        cca = MultiClassCCA(class_configs={1: {"min_size": 200}})
        mask = torch.zeros(1, 3, 32, 32)
        mask[0, 1, 14:16, 14:16] = 1.0  # 2×2 = 4 px — below min_size
        out = cca.apply(mask)
        assert out[0, 1].sum() == 0.0

    def test_repr(self):
        cca = MultiClassCCA(class_configs={1: {"min_size": 50}})
        assert "MultiClassCCA" in repr(cca)
