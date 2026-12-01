# Data Layer

Data handling infrastructure for the skin ultrasound pipeline.

## Module Structure

```
src/data/
├── loader.py                   # DataLoader orchestration (dict-like, with caching)
├── lightning_dataloader.py     # PyTorch Lightning DataModules
├── caching.py                  # SHA256-based dataset cache
├── split.py                    # Train/val/test split utilities
├── customtypes/
│   └── data.py                 # Type aliases (Content, DatasetName, CustomName)
├── datasets/
│   ├── base.py                 # BaseDataset abstract class
│   ├── ultras/                 # Supervised dataset — paired (x, y)
│   │   ├── ultras.py
│   │   └── datapair.py
│   └── ultrassompele/          # Inference-only dataset — x only (no labels)
│       ├── ultrassompele.py
│       └── datasingleton.py
├── transforms/
│   ├── resizer.py              # ImageResizer (bilinear / nearest / bicubic)
│   ├── onehot.py               # One-hot encoding
│   └── single_channel_encoder.py  # Maps pixel values 0/128/255 → class indices 0/1/2
├── augmentation/
│   └── geometric.py            # RandomHorizontalFlip, RandomVerticalFlip
└── utils/
    └── saver.py                # TensorImageSaver
```

## DataLoader (`loader.py`)

`DataLoader` is a dict subclass that holds datasets, applies caching, and supports key-based access.

```python
from src.data.loader import DataLoader

loader = DataLoader(
    dsets={
        "train": {"base_path": "data/ultras", "dataset_name": "ultras", ...},
        "valid": {...},
    },
    cache={"cache_path": "data/cache", "njobs": 4},
)

train_dataset = loader["train"]
```

The `DataLoader` is configured via Hydra — `cfg.data.datasets` provides the dict of dataset configs, and `cfg.data.cache` provides the cache config.

## DataModules (`lightning_dataloader.py`)

### SkinDataModule

Standard supervised training. Wraps a `DataLoader` instance.

```python
from src.data.lightning_dataloader import SkinDataModule

dm = SkinDataModule(
    dataloader=loader,
    batch_size=8,
    num_workers=4,
    pin_memory=True,   # recommended when training on a dedicated GPU
)
dm.setup()
train_loader = dm.train_dataloader()
val_loader   = dm.val_dataloader()
```

### UltrassompeleDataModule

Inference-only module for the unlabelled `data/ultrassompele` dataset. Used by `predict.py`.

```python
from src.data.lightning_dataloader import UltrassompeleDataModule

dm = UltrassompeleDataModule(
    base_path="data/ultrassompele",
    transforms=[{"name": "resize", "call_args": {"width": 224, "height": 224}}],
    augmentations=[{"name": "normalize", "init_args": {"mean": [...], "std": [...]}}],
    batch_size=8,
    num_workers=2,
)
dm.setup()
for x_batch, uid_batch in dm.predict_dataloader():
    ...   # x_batch: Tensor, uid_batch: list[str]
```

`predict.py` builds this module automatically from the training config's resize and normalisation settings — no manual configuration required.

## Datasets

### UltrasDataset (supervised)

Loads paired `(x, y)` images from `data/ultras/x/` and `data/ultras/y/`. UIDs are matched by filename stem and sorted by patient number.

### UltrassompeleDataset (inference-only)

Loads single images from a flat directory. Returns `Singleton(x)` named tuples — no labels. Augmentation calls still receive a dummy `y` argument internally to satisfy the shared augmentation interface.

## Caching System (`caching.py`)

Datasets are cached by a SHA256 hash of their config (base path + transforms). The hash is stable — cache is only invalidated when transforms or paths change.

```python
from src.data.caching import Cache
from pathlib import Path

cache = Cache(cache_path=Path("data/cache"))

cache.contains(content)               # bool
cache.get_cache(content, dataset_cls) # load cached dataset
cache.add(dataset, content, njobs=4)  # write to cache
cache.undo_cache()                    # clear all cached data
```

Cache directories are named `dataset-<sha256_hash>/` and contain `x/` and `y/` subdirectories.

## Transforms

### ImageResizer

```python
from src.data.transforms.resizer import ImageResizer

resizer = ImageResizer(method="bilinear")  # or "nearest", "bicubic"
resized = resizer(image, width=224, height=224, is_label=False)
```

| Method | Use case |
|--------|----------|
| `bilinear` | Input images |
| `nearest` | Label/mask images (preserves discrete values) |
| `bicubic` | High-quality input images |

### SingleChannelEncoder

Maps raw label pixel values to class indices:

| Pixel value | Class index | Tissue |
|------------|------------|--------|
| 0 | 0 | Background |
| 128 | 1 | SLEB |
| 255 | 2 | Epidermis |

## Augmentations

All augmentation functions share the signature `(x: Tensor, y: Tensor) -> (Tensor, Tensor)` so the same spatial transform is always applied to both image and label.

- `RandomHorizontalFlip(p=0.1)` — horizontal flip with probability p
- `RandomVerticalFlip(p=0.1)` — vertical flip with probability p
- `normalize(mean, std)` — normalise input tensor (label unchanged)

## Custom Types (`customtypes/data.py`)

```python
Content     = dict[str, Any]           # Dataset configuration dict
DatasetName = Literal["ultras", "ultrassompele"]
CustomName  = str                      # Split key, e.g. "train", "valid"
```

## Performance Tips

- Use `njobs=-1` in the cache config to use all CPU cores when building the cache
- Enable `persistent_workers=True` (default in `SkinDataModule`) to avoid worker restart overhead between epochs
- Enable `pin_memory=True` when training on a dedicated GPU for faster host-to-device transfers
- Cache datasets before long training runs — first epoch is slower without cache
