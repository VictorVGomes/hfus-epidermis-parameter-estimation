"""Visualization test for data augmentation module using real data.

This script loads actual cached data from the dataset, applies the augmentations,
and plots the original vs augmented images side by side.

It does NOT run any model - it only verifies that the augmentations are working.

Usage:
    .venv\Scripts\python.exe tests\test_augmentation_visualization.py

Output:
    A matplotlib figure showing the original and augmented versions of sample
    images for each augmentation type (HorizontalFlip, VerticalFlip, Rotation).
    Saved to: outputs/augmentation_visualization.png
"""

import os

import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

# Import augmentations
from src.data.augmentation.geometric import (
    RandomHorizontalFlip,
    RandomRotation,
    RandomVerticalFlip,
)

print("=" * 60)
print("Data Augmentation Visualization Test (Real Data)")
print("=" * 60)
print("\n1. Loading augmentation configuration from Hydra...")

# Load config - same as train.py uses
config = OmegaConf.load("conf/data/default_datasets.yaml")
datasets_config = config.datasets
train_config = datasets_config.train

aug_configs = train_config.augmentations

print("   ✓ Config loaded from conf/data/default_datasets.yaml")
print("   - Available augmentations in config:")
for aug in aug_configs:
    print(f"       - {aug.name}: {aug.init_args}")

print("\n2. Loading real data from cache...")

# Find the cached dataset
cache_base = "data/cache"
cache_dirs = [
    d
    for d in os.listdir(cache_base)
    if os.path.isdir(os.path.join(cache_base, d))
]

if cache_dirs:
    # Use the first available cache
    cache_path = os.path.join(cache_base, cache_dirs[0])
    print(f"   Using cache: {cache_dirs[0]}")

    # Get list of available samples
    x_dir = os.path.join(cache_path, "x")
    y_dir = os.path.join(cache_path, "y")

    # Get sample files
    x_files = sorted([f for f in os.listdir(x_dir) if f.endswith(".png")])

    if x_files:
        # Use first sample
        sample_name = x_files[0]
        print(f"   Loading sample: {sample_name}")

        # Load input image
        x_path = os.path.join(x_dir, sample_name)
        x_img = Image.open(x_path)
        x = torch.from_numpy(np.array(x_img)).permute(2, 0, 1).float() / 255.0

        # Try to load corresponding label
        y_path = os.path.join(y_dir, sample_name)
        if os.path.exists(y_path):
            y_img = Image.open(y_path)
            y = torch.from_numpy(np.array(y_img)).unsqueeze(0).float()
            # Normalize label to 0-1 range (unique values)
            y_unique = torch.unique(y)
            if len(y_unique) > 1:
                y_min, y_max = y_unique.min(), y_unique.max()
                y = (y - y_min) / (y_max - y_min + 1e-8)
        else:
            # Create dummy label if not found
            y = torch.zeros(1, x.shape[1], x.shape[2])

        print("   ✓ Loaded real data!")
        print(f"   - Input shape: {x.shape}")
        print(f"   - Label shape: {y.shape}")
        print(f"   - Input range: [{x.min():.3f}, {x.max():.3f}]")
        print(f"   - Label unique values: {len(torch.unique(y))}")
    else:
        raise Exception("No cached samples found")
else:
    raise Exception("No cache directories found")

print("\n3. Testing augmentations...")


def normalize_for_display(tensor):
    """Normalize tensor to [0, 1] range for display."""
    if tensor.shape[0] == 1:
        arr = tensor.squeeze(0).numpy()
    else:
        arr = tensor.permute(1, 2, 0).numpy()

    arr = arr - arr.min()
    if arr.max() > 0:
        arr = arr / arr.max()

    return np.clip(arr, 0, 1)


def plot_augmentation(aug_name, x_orig, y_orig, x_aug, y_aug, axes, idx):
    """Plot original and augmented data side by side."""
    row = idx * 2

    # Input visualization
    x_disp = normalize_for_display(x_orig)
    if x_disp.ndim == 2:
        axes[row, 0].imshow(x_disp, cmap="gray")
    else:
        axes[row, 0].imshow(x_disp)
    axes[row, 0].set_title(f"{aug_name}\nOriginal Input")
    axes[row, 0].axis("off")

    # Label visualization
    y_disp = normalize_for_display(y_orig)
    if y_disp.ndim == 2:
        axes[row, 1].imshow(y_disp, cmap="tab10")
    else:
        axes[row, 1].imshow(y_disp)
    axes[row, 1].set_title(f"{aug_name}\nOriginal Label")
    axes[row, 1].axis("off")

    # Augmented input
    x_aug_disp = normalize_for_display(x_aug)
    if x_aug_disp.ndim == 2:
        axes[row + 1, 0].imshow(x_aug_disp, cmap="gray")
    else:
        axes[row + 1, 0].imshow(x_aug_disp)
    axes[row + 1, 0].set_title(f"{aug_name}\nAugmented Input")
    axes[row + 1, 0].axis("off")

    # Augmented label
    y_aug_disp = normalize_for_display(y_aug)
    if y_aug_disp.ndim == 2:
        axes[row + 1, 1].imshow(y_aug_disp, cmap="tab10")
    else:
        axes[row + 1, 1].imshow(y_aug_disp)
    axes[row + 1, 1].set_title(f"{aug_name}\nAugmented Label")
    axes[row + 1, 1].axis("off")


# Create figure with subplots
fig, axes = plt.subplots(6, 2, figsize=(10, 18))
fig.suptitle(
    f"Data Augmentation Visualization Test\nReal Data: {sample_name}\n(Top: Original, Bottom: Augmented)",
    fontsize=14,
    fontweight="bold",
)

# Test 1: Horizontal Flip
print("   Testing RandomHorizontalFlip (p=1.0)...")
aug = RandomHorizontalFlip(p=1.0)
x_aug, y_aug = aug(x.clone(), y.clone())
plot_augmentation("RandomHorizontalFlip", x, y, x_aug, y_aug, axes, 0)
print("      ✓ Horizontal flip applied successfully")

# Test 2: Vertical Flip
print("   Testing RandomVerticalFlip (p=1.0)...")
aug = RandomVerticalFlip(p=1.0)
x_aug, y_aug = aug(x.clone(), y.clone())
plot_augmentation("RandomVerticalFlip", x, y, x_aug, y_aug, axes, 1)
print("      ✓ Vertical flip applied successfully")

# Test 3: Rotation
print("   Testing RandomRotation (degrees=30, p=1.0)...")
aug = RandomRotation(degrees=30, p=1.0)
x_aug, y_aug = aug(x.clone(), y.clone())
plot_augmentation("RandomRotation", x, y, x_aug, y_aug, axes, 2)
print("      ✓ Rotation applied successfully")

print("\n4. Saving visualization...")

plt.tight_layout()
output_path = "outputs/augmentation_visualization.png"
os.makedirs("outputs", exist_ok=True)
plt.savefig(output_path, dpi=150, bbox_inches="tight")
plt.close()

print(f"   ✓ Saved to: {output_path}")

print("\n" + "=" * 60)
print("✅ All augmentations tested successfully!")
print("=" * 60)
print(f"\nThe visualization shows real ultrasound skin data ({sample_name})")
print("augmented with each transformation:")
print("  - RandomHorizontalFlip: Flips images horizontally")
print("  - RandomVerticalFlip: Flips images vertically")
print("  - RandomRotation: Rotates images by random angles")
print("\nEach augmentation applies the SAME transformation to both")
print("input (x) and label (y) tensors to maintain alignment.")
