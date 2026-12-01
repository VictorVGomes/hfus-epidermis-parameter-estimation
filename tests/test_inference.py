"""Unit tests for the pure (torch-free) helpers of src/segmentation/inference.py.

The checkpoint-loading / regression paths import torch and scikit-learn,
whose native runtimes conflict on Windows (see the coverage omit for
``src/segmentation/inference.py``); those paths are covered end-to-end by predict/app.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.segmentation.inference import default_device, extract_features

_CLASSES = {"background": 0, "sleb": 1, "epidermis": 2}


def _toy_mask() -> np.ndarray:
    """32x32 mask with a horizontal epidermis band over SLEB over bg."""
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[10:14, 4:28] = 2  # epidermis
    mask[14:18, 4:28] = 1  # sleb
    return mask


def test_default_device() -> None:
    import torch

    assert isinstance(default_device(), torch.device)


def test_extract_features_morphological() -> None:
    mask = _toy_mask()
    feats = extract_features(mask, None, "morphological", 2, _CLASSES, "epi")
    assert feats["epi_total_area"] == float((mask == 2).sum())
    assert feats["epi_mean_col_height"] == pytest.approx(4.0)


def test_extract_features_intensity() -> None:
    mask = _toy_mask()
    gray = np.full((32, 32), 100, dtype=np.uint8)
    gray[mask == 2] = 200
    feats = extract_features(mask, gray, "intensity", 2, _CLASSES, "epi")
    assert feats["mean_intensity"] == pytest.approx(200.0)
    assert set(feats) >= {"contrast_vs_sleb", "contrast_vs_bg", "grad_mean"}


def test_extract_features_intensity_requires_gray() -> None:
    with pytest.raises(ValueError):
        extract_features(_toy_mask(), None, "intensity", 2, _CLASSES, "epi")


def test_extract_features_unknown_set() -> None:
    with pytest.raises(ValueError):
        extract_features(_toy_mask(), None, "nope", 2, _CLASSES, "epi")
