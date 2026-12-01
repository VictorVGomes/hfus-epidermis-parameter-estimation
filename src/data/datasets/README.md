# Datasets Documentation

This module provides dataset classes for loading and processing skin ultrasound data.

## Available Datasets

| Dataset | Class | Use case |
|---------|-------|---------|
| `ultras` | `UltrasDataset` | Supervised training — paired input/label images |
| `ultrassompele` | `UltrassompeleDataset` | Inference-only — unlabelled images, no ground truth |

---

## UltrasDataset

Loads paired `(x, y)` images from `data/ultras/x/` and `data/ultras/y/`. UIDs are matched by filename stem and sorted by patient number extracted from the `P<N>_<M>` naming convention.

### Directory Structure

```
data/ultras/
├── x/                      # Input ultrasound images (.tif or .png)
│   ├── P001_1.tif
│   └── ...
└── y/                      # Label images — pixel values 0/128/255 → class 0/1/2
    ├── P001_1.tif
    └── ...
```

Label pixel values map to class indices via `SingleChannelEncoder`:

| Pixel value | Class index | Tissue |
|------------|------------|--------|
| 0 | 0 | Background |
| 128 | 1 | SLEB |
| 255 | 2 | Epidermis |

### Usage

```python
from src.data.datasets.ultras import UltrasDataset
from pathlib import Path

dataset = UltrasDataset(
    base_path=Path("data/ultras"),
    transforms=[
        {
            "name": "resize",
            "init_args": {},
            "call_args": {"width": 224, "height": 224},
        },
    ],
    keep_ids={"P001", "P002"},  # optional — filter specific subjects
)

print(f"Dataset size: {dataset.n}")
pair = dataset[0]
x, y = pair.get()  # x: (C, H, W) float, y: (1, H, W) class indices
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `base_path` | `str \| Path` | — | Root directory containing `x/` and `y/` |
| `cached` | `bool` | `False` | Load from SHA256 cache if available |
| `transforms` | `list[dict] \| None` | `None` | Cached pre-processing transforms |
| `keep_ids` | `set \| None` | `None` | Restrict loading to a specific set of UIDs |
| `dataset_name` | `DatasetName` | `"ultras"` | Name identifier used in cache keys |

---

## UltrassompeleDataset

Loads single images from a flat directory — no labels, no `x/y/` subdirectory structure. Returns `Singleton(x)` named tuples. Used by `predict.py` for inference on the unlabelled `data/ultrassompele` dataset.

### Directory Structure

```
data/ultrassompele/
├── P01_29_A.tif
├── P02_59_A.tif
└── ...
```

### Usage

```python
from src.data.datasets.ultrassompele import UltrassompeleDataset
from pathlib import Path

dataset = UltrassompeleDataset(
    base_path="data/ultrassompele",
    transforms=[
        {
            "name": "resize",
            "call_args": {"width": 224, "height": 224},
        },
    ],
)

print(f"Dataset size: {dataset.n}")
singleton = dataset[0]
x = singleton.x           # (C, H, W) float tensor
uid = dataset.uids[0]     # "P01_29_A"
```

This dataset is normally not instantiated directly — `UltrassompeleDataModule` in `src/data/lightning_dataloader.py` wraps it and exposes a `predict_dataloader()` for use in `predict.py`.

---

## DataPair

Represents a single `(x, y)` sample from `UltrasDataset`.

```python
from src.data.datasets.ultras.datapair import DataPair
from pathlib import Path

pair = DataPair(
    uid="P001_1",
    x=Path("data/ultras/x/P001_1.tif"),
    y=Path("data/ultras/y/P001_1.tif"),
    transforms=None,
)

x, y = pair.get()   # x: (C, H, W) float, y: (1, H, W) class indices
pair.show()          # side-by-side matplotlib visualisation
```

---

## Transform Configuration

Transforms are configured as dicts with `name`, `init_args`, and `call_args` keys:

```python
transforms = [
    {
        "name": "resize",
        "init_args": {},               # constructor args (empty for resize)
        "call_args": {"width": 224, "height": 224},
    },
]
```

Available transforms:
- `resize` — `ImageResizer` (bilinear for images, nearest for labels)
- `single_channel_encoder` — maps label pixel values to class indices
- `onehot` — converts class-index labels to one-hot tensors

---

## Integration with DataLoader

```python
from src.data.loader import DataLoader

loader = DataLoader(
    dsets={
        "train": {
            "base_path": "data/ultras",
            "dataset_name": "ultras",
            "transforms": [...],
        },
        "valid": {...},
    },
    cache={"cache_path": "data/cache", "njobs": 4},
)

train_dataset = loader["train"]
```
