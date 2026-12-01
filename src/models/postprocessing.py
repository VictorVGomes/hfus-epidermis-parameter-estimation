"""Post-processing methods for image segmentation.

This module provides various post-processing methods for medical image
segmentation, including:
- Connected Component Analysis (CCA)
- Morphological operations
- Test-Time Augmentation (TTA)
- Boundary refinement
- Gaussian smoothing

Author:
    Victor Vinicus Gomes (UNICAMP)
"""

from typing import List, Optional

import numpy as np
from scipy import ndimage
import torch
from torch import Tensor

# =============================================================================
# Connected Component Analysis
# =============================================================================


class ConnectedComponentAnalysis:
    """Connected Component Analysis for segmentation post-processing.

    CCA is used to identify and manipulate distinct regions in a binary
    or multi-class segmentation mask. Common applications include:
    - Removing small noise regions (morphological cleaning)
    - Keeping only the largest connected component
    - Analyzing lesion characteristics (size, count, etc.)

    Example:
        >>> cca = ConnectedComponentAnalysis(min_size=100)
        >>> mask = torch.zeros(1, 1, 64, 64)
        >>> mask[0, 0, 10:20, 10:20] = 1
        >>> processed_mask = cca.apply(mask, class_idx=1)
    """

    def __init__(
        self,
        min_size: Optional[int] = None,
        keep_largest: bool = True,
        connectivity: int = 1,
    ) -> None:
        """Initialize ConnectedComponentAnalysis.

        Args:
            min_size: Minimum size (in pixels) for a component to be kept.
            keep_largest: If True, keep only the largest connected component.
            connectivity: 1 = 4-connectivity, 2 = 8-connectivity
        """
        self.min_size = min_size
        self.keep_largest = keep_largest
        self.connectivity = connectivity

    def apply(self, mask: Tensor) -> Tensor:
        """Apply CCA to the segmentation mask."""
        device = mask.device
        is_batch = mask.ndim == 4
        is_channelized = is_batch and mask.shape[1] > 1

        if not is_batch:
            mask = mask.unsqueeze(0)
        if not is_channelized:
            mask = mask.unsqueeze(1)

        B, C, H, W = mask.shape
        processed_masks = []

        for b in range(B):
            for c in range(C):
                binary_mask = (mask[b, c] > 0.5).cpu().numpy().astype(float)
                processed = self._process_single_mask(binary_mask)
                # _process_single_mask always returns numpy; convert here
                processed_masks.append(
                    torch.from_numpy(processed.astype(float)).float()
                )

        result = (
            torch.stack(processed_masks, dim=0).view(B, C, H, W).to(device)
        )

        if not is_channelized:
            result = result.squeeze(1)
        if not is_batch:
            result = result.squeeze(0)

        return result

    def _process_single_mask(self, binary_mask) -> np.ndarray:
        """Process a single binary mask.  Always returns a numpy float array."""
        labeled_array, num_components = ndimage.label(
            binary_mask, structure=self._get_structure()
        )

        if num_components == 0:
            return binary_mask.astype(float)

        if self.min_size is not None:
            return self._filter_by_size(labeled_array, num_components)
        elif self.keep_largest:
            return self._keep_largest_component(labeled_array, num_components)

        return binary_mask.astype(float)

    def _get_structure(self):
        """Return numpy structuring element for ndimage.label, or None."""
        if self.connectivity == 2:
            return np.ones((3, 3), dtype=int)
        return None

    def _filter_by_size(
        self, labeled_array, num_components: int
    ) -> np.ndarray:
        """Keep only components whose pixel count >= min_size."""
        filtered = np.zeros_like(labeled_array, dtype=float)
        for component_id in range(1, num_components + 1):
            if (labeled_array == component_id).sum() >= self.min_size:
                filtered[labeled_array == component_id] = 1.0
        return filtered

    def _keep_largest_component(
        self, labeled_array, num_components: int
    ) -> np.ndarray:
        """Keep only the largest connected component."""
        if num_components == 1:
            return (labeled_array > 0).astype(float)
        component_sizes = {
            cid: (labeled_array == cid).sum()
            for cid in range(1, num_components + 1)
        }
        largest_id = max(component_sizes, key=lambda k: component_sizes[k])
        return (labeled_array == largest_id).astype(float)

    def get_component_info(
        self, mask: Tensor, class_idx: Optional[int] = None
    ) -> List[dict]:
        """Get information about connected components."""
        is_batch = mask.ndim == 4
        is_channelized = is_batch and mask.shape[1] > 1

        if not is_batch:
            mask = mask.unsqueeze(0)
        if not is_channelized:
            mask = mask.unsqueeze(1)

        B, C, H, W = mask.shape
        results = []

        for b in range(B):
            for c in range(C):
                binary_mask = (mask[b, c] > 0.5).cpu().numpy().astype(int)
                labeled_array, num_components = ndimage.label(binary_mask)

                component_info = {
                    "num_components": num_components,
                    "component_sizes": [],
                    "largest_component_size": 0,
                    "total_foreground_pixels": int(binary_mask.sum()),
                }

                if num_components > 0:
                    sizes = [
                        (labeled_array == i).sum()
                        for i in range(1, num_components + 1)
                    ]
                    component_info["component_sizes"] = [int(s) for s in sizes]
                    component_info["largest_component_size"] = int(max(sizes))

                results.append(component_info)

        return results

    def __repr__(self) -> str:
        return f"ConnectedComponentAnalysis(min_size={self.min_size}, keep_largest={self.keep_largest})"


def apply_cca_postprocessing(
    predictions: Tensor,
    min_size: Optional[int] = None,
    keep_largest: bool = True,
    connectivity: int = 1,
) -> Tensor:
    """Apply Connected Component Analysis as a post-processing step."""
    cca = ConnectedComponentAnalysis(
        min_size=min_size,
        keep_largest=keep_largest,
        connectivity=connectivity,
    )
    return cca.apply(predictions)


# =============================================================================
# Morphological Operations
# =============================================================================


class MorphologicalOperations:
    """Morphological operations for segmentation post-processing.

    Provides: dilation, erosion, opening, closing, morphological_gradient

    Example:
        >>> morph = MorphologicalOperations(operation='opening', kernel_size=5)
        >>> processed = morph.apply(mask, class_idx=1)
    """

    OPERATIONS = [
        "dilation",
        "erosion",
        "opening",
        "closing",
        "morphological_gradient",
    ]

    def __init__(
        self,
        operation: str = "opening",
        kernel_size: int = 5,
        iterations: int = 1,
    ) -> None:
        """Initialize MorphologicalOperations.

        Args:
            operation: One of 'dilation', 'erosion', 'opening', 'closing', 'morphological_gradient'
            kernel_size: Size of the structuring element (must be odd)
            iterations: Number of times to apply the operation
        """
        if operation not in self.OPERATIONS:
            raise ValueError(
                f"Unknown operation: {operation}. Choose from {self.OPERATIONS}"
            )

        self.operation = operation
        self.kernel_size = kernel_size
        self.iterations = iterations

    def apply(self, mask: Tensor) -> Tensor:
        """Apply morphological operation to the mask."""
        device = mask.device
        is_batch = mask.ndim == 4
        is_channelized = is_batch and mask.shape[1] > 1

        if not is_batch:
            mask = mask.unsqueeze(0)
        if not is_channelized:
            mask = mask.unsqueeze(1)

        B, C, H, W = mask.shape
        kernel = self._get_kernel()
        processed_masks = []

        for b in range(B):
            for c in range(C):
                binary_mask = (mask[b, c] > 0.5).cpu().numpy().astype(float)
                processed = self._apply_operation(binary_mask, kernel)
                processed_masks.append(torch.from_numpy(processed))

        result = (
            torch.stack(processed_masks, dim=0).view(B, C, H, W).to(device)
        )

        if not is_channelized:
            result = result.squeeze(1)
        if not is_batch:
            result = result.squeeze(0)

        return result

    def _get_kernel(self) -> torch.Tensor:
        """Get the structuring element kernel."""
        return torch.ones(
            self.kernel_size, self.kernel_size, dtype=torch.uint8
        )

    def _apply_operation(
        self, binary_mask: np.ndarray, kernel: torch.Tensor
    ) -> np.ndarray:
        """Apply the morphological operation."""
        from scipy.ndimage import (
            binary_closing,
            binary_dilation,
            binary_erosion,
            binary_opening,
        )

        ops = {
            "dilation": binary_dilation,
            "erosion": binary_erosion,
            "opening": binary_opening,
            "closing": binary_closing,
        }

        if self.operation == "morphological_gradient":
            dilated = binary_dilation(
                binary_mask,
                structure=kernel.numpy(),
                iterations=self.iterations,
            )
            eroded = binary_erosion(
                binary_mask,
                structure=kernel.numpy(),
                iterations=self.iterations,
            )
            return np.logical_xor(dilated, eroded).astype(binary_mask.dtype)

        operation_fn = ops[self.operation]
        result = operation_fn(
            binary_mask, structure=kernel.numpy(), iterations=self.iterations
        )
        return result.astype(binary_mask.dtype)

    def __repr__(self) -> str:
        return f"MorphologicalOperations(operation='{self.operation}', kernel_size={self.kernel_size})"


class HoleFilling:
    """Fill holes inside regions in segmentation masks.

    Example:
        >>> hole_filler = HoleFilling(min_hole_size=10)
        >>> processed = hole_filler.apply(mask, class_idx=1)
    """

    def __init__(self, min_hole_size: Optional[int] = None) -> None:
        """Initialize HoleFilling.

        Args:
            min_hole_size: Minimum size of hole to fill. If None, fill all holes.
        """
        self.min_hole_size = min_hole_size

    def apply(self, mask: Tensor) -> Tensor:
        """Fill holes in the mask."""
        device = mask.device
        is_batch = mask.ndim == 4
        is_channelized = is_batch and mask.shape[1] > 1

        if not is_batch:
            mask = mask.unsqueeze(0)
        if not is_channelized:
            mask = mask.unsqueeze(1)

        B, C, H, W = mask.shape
        processed_masks = []

        for b in range(B):
            for c in range(C):
                binary_mask = (mask[b, c] > 0.5).cpu().numpy().astype(int)
                filled = self._fill_holes(binary_mask)
                processed_masks.append(torch.from_numpy(filled))

        result = (
            torch.stack(processed_masks, dim=0).view(B, C, H, W).to(device)
        )

        if not is_channelized:
            result = result.squeeze(1)
        if not is_batch:
            result = result.squeeze(0)

        return result

    def _fill_holes(self, binary_mask: np.ndarray) -> np.ndarray:
        """Fill holes in binary mask."""
        from scipy.ndimage import binary_fill_holes, label

        if self.min_hole_size is not None:
            inverted = 1 - binary_mask
            labeled, num_features = label(inverted)

            result = binary_mask.copy()
            for component_id in range(1, num_features + 1):
                component_size = (labeled == component_id).sum()
                if component_size >= self.min_hole_size:
                    result[labeled == component_id] = 1
            return result
        else:
            return binary_fill_holes(binary_mask).astype(binary_mask.dtype)

    def __repr__(self) -> str:
        return f"HoleFilling(min_hole_size={self.min_hole_size})"


# =============================================================================
# Gaussian Smoothing
# =============================================================================


class GaussianSmoothing:
    """Apply Gaussian smoothing to segmentation predictions.

    Example:
        >>> smoother = GaussianSmoothing(sigma=1.5)
        >>> smoothed = smoother.apply(predictions)
    """

    def __init__(self, sigma: float = 1.0) -> None:
        """Initialize GaussianSmoothing.

        Args:
            sigma: Standard deviation for Gaussian kernel.
        """
        self.sigma = sigma

    def apply(self, predictions: Tensor) -> Tensor:
        """Apply Gaussian smoothing to predictions."""
        from torchvision.transforms.functional import gaussian_blur

        kernel_size = int(6 * self.sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_size = max(3, kernel_size)

        smoothed = gaussian_blur(
            predictions,
            kernel_size=[kernel_size, kernel_size],
            sigma=[self.sigma, self.sigma],
        )
        return smoothed

    def __repr__(self) -> str:
        return f"GaussianSmoothing(sigma={self.sigma})"


# =============================================================================
# Boundary Refinement
# =============================================================================


class BoundaryRefinement:
    """Refine segmentation boundaries using morphological operations.

    Example:
        >>> refinement = BoundaryRefinement(iterations=2)
        >>> refined = refinement.apply(predictions, class_idx=1)
    """

    def __init__(
        self,
        iterations: int = 1,
        boundary_width: int = 2,
    ) -> None:
        """Initialize BoundaryRefinement.

        Args:
            iterations: Number of refinement iterations
            boundary_width: Width of boundary expansion
        """
        self.iterations = iterations
        self.boundary_width = boundary_width

    def apply(self, mask: Tensor, class_idx: Optional[int] = None) -> Tensor:
        """Refine boundaries in the segmentation mask."""
        device = mask.device
        is_batch = mask.ndim == 4
        is_channelized = is_batch and mask.shape[1] > 1

        if not is_batch:
            mask = mask.unsqueeze(0)
        if not is_channelized:
            mask = mask.unsqueeze(1)

        result = mask.clone()

        for _ in range(self.iterations):
            result = self._refine_boundaries(result, class_idx)

        if not is_channelized:
            result = result.squeeze(1)
        if not is_batch:
            result = result.squeeze(0)

        return result.to(device)

    def _refine_boundaries(
        self, mask: Tensor, class_idx: Optional[int] = None
    ) -> Tensor:
        """Refine boundaries using morphological operations."""
        from scipy.ndimage import binary_dilation, binary_erosion

        B, C, H, W = mask.shape
        kernel = torch.ones(
            self.boundary_width * 2 + 1,
            self.boundary_width * 2 + 1,
            dtype=torch.uint8,
        )
        processed = []

        for b in range(B):
            for c in range(C):
                if class_idx is not None and c != class_idx:
                    processed.append(mask[b, c])
                    continue

                binary_mask = (mask[b, c] > 0.5).cpu().numpy().astype(float)

                dilated = binary_dilation(
                    binary_mask, structure=kernel.numpy(), iterations=1
                )
                eroded = binary_erosion(
                    binary_mask, structure=kernel.numpy(), iterations=1
                )

                boundary = dilated & ~eroded
                refined = (binary_mask > 0) | boundary

                processed.append(
                    torch.from_numpy(refined.astype(binary_mask.dtype))
                )

        return torch.stack(processed, dim=0).view(B, C, H, W)

    def __repr__(self) -> str:
        return f"BoundaryRefinement(iterations={self.iterations}, boundary_width={self.boundary_width})"


# =============================================================================
# Multi-Class CCA
# =============================================================================


class MultiClassCCA:
    """Multi-class Connected Component Analysis with per-class settings.

    Example:
        >>> cca = MultiClassCCA({
        ...     1: {'min_size': 50},
        ...     2: {'keep_largest': True},
        ... })
        >>> mask = torch.randint(0, 4, (1, 4, 64, 64))
        >>> processed = cca.apply(mask)
    """

    def __init__(self, class_configs: dict, connectivity: int = 1) -> None:
        """Initialize MultiClassCCA.

        Args:
            class_configs: Dictionary mapping class indices to their CCA config.
            connectivity: Connectivity for component labeling.
        """
        self.class_configs = class_configs
        self.connectivity = connectivity

    def apply(self, mask: Tensor) -> Tensor:
        """Apply CCA with per-class settings."""
        B, C, H, W = mask.shape

        if C == 1:
            mask = mask.squeeze(1)

        result = torch.zeros_like(mask)

        for class_idx, config in self.class_configs.items():
            if class_idx >= C:
                continue

            cca = ConnectedComponentAnalysis(
                min_size=config.get("min_size"),
                keep_largest=config.get("keep_largest", False),
                connectivity=self.connectivity,
            )

            for b in range(B):
                class_mask = mask[b, class_idx]  # (H, W)
                processed = cca.apply(class_mask)  # returns (H, W)
                result[b, class_idx] = processed

        return result

    def __repr__(self) -> str:
        return f"MultiClassCCA(class_configs={self.class_configs})"


# =============================================================================
# Median Filtering
# =============================================================================


class MedianFiltering:
    """Apply median filter to segmentation predictions.

    Median filtering removes salt-and-pepper noise while preserving edges
    better than Gaussian smoothing. It is particularly well-suited to
    ultrasound images that exhibit speckle noise.

    The filter operates per-channel on the probability/logit map and
    is applied before argmax is taken.

    Args:
        kernel_size: Side length of the square median filter window (odd integer).

    Example:
        >>> mf = MedianFiltering(kernel_size=3)
        >>> smoothed = mf.apply(predictions)  # (B, C, H, W) → (B, C, H, W)
    """

    def __init__(self, kernel_size: int = 3) -> None:
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd.")
        self.kernel_size = kernel_size

    def apply(self, predictions: Tensor) -> Tensor:
        """Apply median filter to each channel of the predictions.

        Args:
            predictions: Tensor of shape (B, C, H, W).

        Returns:
            Median-filtered tensor of same shape.
        """
        from scipy.ndimage import median_filter

        device = predictions.device
        np_preds = predictions.cpu().float().numpy()
        B, C, H, W = np_preds.shape
        out = np_preds.copy()

        for b in range(B):
            for c in range(C):
                out[b, c] = median_filter(
                    np_preds[b, c], size=self.kernel_size
                )

        return torch.from_numpy(out).to(device)

    def __repr__(self) -> str:
        return f"MedianFiltering(kernel_size={self.kernel_size})"


# =============================================================================
# Convex Hull Post-processing
# =============================================================================


class ConvexHullPostprocessing:
    """Enforce convex shapes on per-class segmentation regions.

    Replaces each connected foreground region with its convex hull.
    Useful when the segmented structure (e.g. a lesion) is known to be
    convex-shaped, as it fills concavities and smooths irregular boundaries.

    Background class (index 0) is skipped by default.

    Args:
        skip_background: If True, class index 0 is left unchanged.

    Example:
        >>> ch = ConvexHullPostprocessing()
        >>> convex = ch.apply(one_hot_mask)  # (B, C, H, W) → (B, C, H, W)
    """

    def __init__(self, skip_background: bool = True) -> None:
        self.skip_background = skip_background

    def apply(self, mask: Tensor) -> Tensor:
        """Apply convex hull to every foreground channel.

        Args:
            mask: One-hot tensor of shape (B, C, H, W) with values in [0, 1].

        Returns:
            Tensor of same shape with convex hulls applied.
        """
        import numpy as np
        from scipy.spatial import ConvexHull

        device = mask.device
        B, C, H, W = mask.shape
        out = mask.clone().cpu().numpy().astype(bool)

        for b in range(B):
            start_c = 1 if self.skip_background else 0
            for c in range(start_c, C):
                binary = out[b, c]
                if not binary.any():
                    continue
                # Get coordinates of foreground pixels
                ys, xs = np.where(binary)
                if len(ys) < 3:
                    continue
                points = np.stack([xs, ys], axis=1).astype(float)
                try:
                    hull = ConvexHull(points)
                    # Rasterise hull: fill all pixels inside the convex polygon
                    np.zeros_like(binary)
                    from matplotlib.path import Path

                    path = Path(points[hull.vertices])
                    yy, xx = np.mgrid[0:H, 0:W]
                    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
                    inside = path.contains_points(grid).reshape(H, W)
                    out[b, c] = binary | inside
                except Exception:
                    pass  # keep original if hull fails

        return torch.from_numpy(out.astype("float32")).to(device)

    def __repr__(self) -> str:
        return (
            f"ConvexHullPostprocessing(skip_background={self.skip_background})"
        )


# =============================================================================
# Convenience Functions
# =============================================================================


def apply_morphological_operation(
    mask: Tensor,
    operation: str = "opening",
    kernel_size: int = 5,
    iterations: int = 1,
    class_idx: Optional[int] = None,
) -> Tensor:
    """Apply morphological operation to segmentation mask."""
    morph = MorphologicalOperations(
        operation=operation,
        kernel_size=kernel_size,
        iterations=iterations,
    )
    return morph.apply(mask)


def fill_holes(
    mask: Tensor,
    min_hole_size: Optional[int] = None,
    class_idx: Optional[int] = None,
) -> Tensor:
    """Fill holes in segmentation mask."""
    filler = HoleFilling(min_hole_size=min_hole_size)
    return filler.apply(mask)


def smooth_predictions(
    predictions: Tensor,
    sigma: float = 1.0,
) -> Tensor:
    """Apply Gaussian smoothing to predictions."""
    smoother = GaussianSmoothing(sigma=sigma)
    return smoother.apply(predictions)


def refine_boundaries(
    mask: Tensor,
    iterations: int = 1,
    boundary_width: int = 2,
    class_idx: Optional[int] = None,
) -> Tensor:
    """Refine segmentation boundaries."""
    refinement = BoundaryRefinement(
        iterations=iterations,
        boundary_width=boundary_width,
    )
    return refinement.apply(mask, class_idx=class_idx)
