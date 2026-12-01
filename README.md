# HFUS Epidermis Parameter Estimation

Code for the master's dissertation *Deep Learning-Based Morphological Parameter Estimation of
Skin Layers from Ultrasound Images* (UNICAMP, 2026). The pipeline estimates the **thickness and
echogenicity of the epidermis** from high-frequency ultrasound (HFUS) images in two
interpretable stages: a segmentation network trained on the public ULTRAS dataset delineates
the epidermis and the subepidermal low-echogenic band (SLEB), and linear regression models map
features of the segmented epidermis to the manual measurements.

## Data and models

This repository contains code only. No images, participant measurements, train/test split
files or trained models are included:

- **ULTRAS** (segmentation training) is public: https://doi.org/10.17632/5p7fxjt7vs.1
- **Ultrassom Pele** (estimation target) is not public; its images, measurements
  (`DADOS_NUMERICOS.xlsx`) and the 144/40 train/test split are available on request from the
  authors of the study that released it (Vergilio et al., 2025,
  https://doi.org/10.1016/j.bspc.2024.106962).
- Trained segmentation checkpoints and regression models are not distributed.

## Overview

The system segments ultrasound images into background, SLEB, and epidermis layers using encoder-decoder architectures. It supports multiple model families, a configurable post-processing pipeline, and two modes of operation: supervised training on labelled data (`data/ultras`) and inference on unlabelled data (`data/ultrassompele`).

## Features

- **Multiple architectures**: UNet, AttentionUNet, ResidualUNet, TIMM backbones, Segmentation Models PyTorch (DPT/UNet++/DeepLabV3), DINOv3, JEPA
- **Modular configuration**: Hydra-managed YAML configs for models, losses, optimizers, schedulers, callbacks, and post-processing — all composable and overridable from the CLI
- **Training pipeline**: PyTorch Lightning training loop with SWA, EarlyStopping, ModelCheckpoint, and LR monitoring
- **Inference pipeline**: `predict.py` runs inference on unlabelled images, automatically reading preprocessing settings from the training run's Hydra config
- **Post-processing**: Configurable chain — ConnectedComponentAnalysis → HoleFilling → MorphologicalOperations — applied after training and available standalone
- **Test-Time Augmentation**: H-flip, V-flip, and HV-flip averaging during post-processing evaluation (disabled by default)
- **Measurement estimation**: `measure.py` extracts morphological and intensity features from segmentation masks and fits 10 regression models to estimate epidermis thickness (μm) and echogenicity, with publication-quality plots via `regression_utils.py`
- **Caching system**: SHA256-hashed dataset cache for fast repeated loading
- **Comprehensive tests**: pytest suite covering data, models, and core modules

## Installation

### Install UV

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

For other installation methods, see the [uv documentation](https://docs.astral.sh/uv/getting-started/installation/).

Requires Python >= 3.12.0.

### Sync Dependencies

```bash
uv sync
```

This creates `.venv/`, installs all dependencies from `pyproject.toml`, and uses `uv.lock` for reproducible builds. PyTorch is installed with CUDA 12.4 support.

## UV Quick Reference

```bash
# Run training
uv run src/segmentation/train.py

# Run inference on unlabelled dataset
uv run src/segmentation/predict.py checkpoint=outputs/2026-03-16/20-26-15/best.ckpt

# Run tests
uv run pytest tests/ -v

# Run tests with coverage
uv run pytest --cov=src tests/ --cov-report=term-missing

# Add/remove packages
uv add package_name
uv remove package_name

# Update dependencies
uv sync --upgrade
```

## Training

### Quick start

```bash
uv run src/segmentation/train.py
```

By default this uses the `segmentation_model_pytorch` model with settings from `conf/train.yaml`. Outputs (checkpoints, logs, validation results) are saved to `outputs/<date>/<time>/`.

### Model variants

Pre-built entry-point configs cover all supported architectures:

```bash
# UNet variants (run on any GPU)
uv run src/segmentation/train.py --config-name train_residual_unet
uv run src/segmentation/train.py --config-name train_attention_unet

# TIMM / SegModels / DINOv3 / JEPA (larger GPU recommended)
uv run src/segmentation/train.py --config-name train_large_gpu_timm
uv run src/segmentation/train.py --config-name train_large_gpu_seg_model_pt
uv run src/segmentation/train.py --config-name train_large_gpu_dinov3
uv run src/segmentation/train.py --config-name train_large_gpu_jepa
```

### Overriding config values

```bash
# Change model
uv run src/segmentation/train.py training.model=unet

# Change batch size and learning rate
uv run src/segmentation/train.py data.lightning_datamodule.batch_size=16 training.optimizer.lr=1e-4

# Change max epochs
uv run src/segmentation/train.py training.trainer.max_epochs=200

# Override data path
uv run src/segmentation/train.py data.datasets.train.base_path=data/ultras
```

### What training saves

Each run creates `outputs/<date>/<time>/` containing:
- `best.ckpt` — best checkpoint by `val/loss`
- `validation_results.json` — final metrics
- `.hydra/config.yaml` — full resolved config (used by `predict.py`)
- Post-processing comparison images in `postprocessing/images/`

## Inference

`predict.py` loads a trained checkpoint and runs inference on the unlabelled `data/ultrassompele` dataset. It automatically reads the resize and normalisation settings from the training run's Hydra config, so preprocessing always matches what the model was trained with.

```bash
uv run src/segmentation/predict.py checkpoint=outputs/2026-03-16/20-26-15/best.ckpt
```

Outputs are saved alongside the predict run in `outputs/<date>/<time>/predictions/`:
- `raw/<uid>.npy` — raw argmax predictions
- `postprocessed/<uid>.npy` — post-processed predictions
- `images/<uid>.png` — 3-panel comparison: Input | Raw | Post-processed

Override data path or batch size:
```bash
uv run src/segmentation/predict.py \
  checkpoint=outputs/.../best.ckpt \
  data.base_path=data/ultrassompele \
  data.batch_size=4
```

## Data Format

### Supervised dataset (`data/ultras`)

```
data/ultras/
├── x/          # Input ultrasound images (.tif or .png)
│   ├── P001_1.tif
│   └── ...
└── y/          # Label images — pixel values 0/128/255 map to background/SLEB/epidermis
    ├── P001_1.tif
    └── ...
```

Files in `x/` and `y/` must share the same stem. UIDs are sorted by patient number extracted from the `P<N>_<M>` naming convention.

### Inference-only dataset (`data/ultrassompele`)

```
data/ultrassompele/
├── P001_1.tif
└── ...
```

Flat directory — no labels, no subdirectory.

## Project Structure

```
ultrasound_skin/
├── conf/                       # Hydra configuration (see conf/README.md)
│   ├── train.yaml              # Default training entry point
│   ├── train_*.yaml            # Per-architecture entry points
│   ├── predict.yaml            # Inference entry point
│   ├── training/               # Model, loss, optimizer, scheduler, callbacks
│   ├── data/                   # Dataset, datamodule, cache, splits
│   └── postprocessing/         # Post-processing pipeline
├── src/
│   ├── segmentation/           # Train / infer / post-process the seg model
│   │   ├── train.py            #   training script
│   │   ├── predict.py          #   inference on unlabelled data
│   │   ├── inference.py        #   shared checkpoint load + folder inference
│   │   └── postprocess.py      #   post-processing (also usable standalone)
│   ├── regression/             # Masks → features → biomarker estimates
│   │   ├── measure.py          #   features + regression per experiment
│   │   ├── fit_regressors.py   #   fit + persist the best model per task
│   │   └── regression_utils.py #   model registry, feature selection, plots
│   ├── reporting/              # Publication figures + metric summaries
│   │   ├── make_diagrams.py    #   pipeline / architecture diagrams
│   │   ├── extract_curves.py   #   TensorBoard scalars → CSV
│   │   ├── plot_curves.py      #   training-curve figures
│   │   ├── count_params.py     #   parameter counts
│   │   └── summarize_metrics.py#   best-checkpoint metric summary
│   ├── pipelines/              # End-to-end orchestrators (thin wiring)
│   │   ├── run_pipeline.py     #   train → predict → measure → report
│   │   └── run_regression_pipeline.py
│   ├── app.py                  # Streamlit demo
│   ├── build_release.py        # Assemble the shareable release/ bundle
│   ├── utils.py                # Callback/config/result utilities
│   ├── data/                   # Data pipeline (see src/data/README.md)
│   │   ├── loader.py
│   │   ├── lightning_dataloader.py
│   │   ├── caching.py
│   │   ├── split.py
│   │   ├── datasets/
│   │   │   ├── ultras/         # Supervised dataset (x + y pairs)
│   │   │   └── ultrassompele/  # Inference-only dataset (x only)
│   │   ├── transforms/         # Resize, one-hot encoding, channel mapping
│   │   └── augmentation/       # Geometric augmentations
│   └── models/                 # Model architectures (see src/models/README.md)
│       ├── lightning_model.py
│       ├── architectures/      # UNet, AttentionUNet, ResidualUNet, TIMM, DinoV3, JEPA, SMP
│       ├── convolutional.py
│       ├── losses.py
│       ├── callbacks/          # SWA trigger, JEPA EMA
│       └── postprocessing.py
├── tests/                      # pytest suite (see tests/README.md)
├── data/                       # Datasets and cache (not committed)
│   ├── ultras/
│   ├── ultrassompele/
│   └── cache/
├── outputs/                    # Training and inference outputs (not committed)
├── pyproject.toml
└── uv.lock
```

## Caching System

Processed datasets are cached by SHA256 hash of the dataset config (base path + transforms). Cache is stored under `data/cache/`.

```python
from src.data.caching import Cache
from pathlib import Path

cache = Cache(cache_path=Path("data/cache"))
# Passed to DataLoader — caching is automatic
```

Cache is invalidated automatically when transforms or base path change.

## Post-processing

The pipeline runs automatically at the end of training and can be used standalone via `src/segmentation/postprocess.py`. Steps applied in order after argmax:

1. **ConnectedComponentAnalysis** — remove spurious small blobs (min_size=50 px)
2. **HoleFilling** — fill internal holes in predicted regions
3. **MorphologicalOperations** (closing) — seal boundary gaps

TTA (test-time augmentation) is disabled by default. When enabled, predictions are averaged over identity, H-flip, V-flip, and HV-flip.

## Measurement Estimation

`measure.py` runs two regression experiments on top of the segmentation outputs:

| Experiment | Target | Features |
|-----------|--------|---------|
| Thickness | `ESPESSURA_EPIDERME` (μm) | 16 morphological features from the epidermis mask |
| Echogenicity | `ECOGENICIDADE_EPIDERME` (a.u.) | 20 intensity/texture features from epidermis pixels |

```bash
uv run src/regression/measure.py                        # both experiments
uv run src/regression/measure.py --task thickness
uv run src/regression/measure.py --task echogenicity
```

Ten regression models are evaluated: Linear, Ridge, PLS, PCR, KNN, SVR (RBF), Random Forest, Gradient Boosting, Orthogonal (Deming/ODR), and Quantile (q = 0.5). Feature selection uses Pearson |r| ≥ 0.10 (p < 0.05) followed by greedy collinearity pruning at |r| ≥ 0.85.

Outputs go to `outputs/skin_regression/{thickness,echogenicity}/`:
- `metrics.csv` / `metrics.json` — per-model MAE, RMSE, R², Pearson r
- `plots/` — predicted-vs-actual, residuals, Bland–Altman, error distribution, feature importance, and more (300 DPI PNG + PDF)

Ground truth is read from `data/ultrassompele/DADOS_NUMERICOS.xlsx`. Train/test splits are loaded from `data/ultrassompele_splits/` (`samples_train.csv`, `samples_test.csv`; not included, see *Data and models*).

## Testing

```bash
# Run all tests
uv run pytest tests/ -v

# With coverage
uv run pytest --cov=src tests/ --cov-report=term-missing

# HTML report
uv run pytest --cov=src tests/ --cov-report=html
```

Target: >85% overall coverage.

## Dependencies

### Core
- `torch >= 2.6.0` (CUDA 12.4)
- `torchvision >= 0.21.0`
- `lightning >= 2.5.0`

### Model libraries
- `segmentation-models-pytorch >= 0.5.0`
- `timm >= 0.9.0`

### Data processing
- `numpy >= 1.24.0`
- `opencv-python >= 4.11.0`
- `scipy >= 1.11.0`
- `scikit-learn >= 1.3.0`

### Utilities
- `hydra-core >= 1.3.1`
- `loguru >= 0.7.0`
- `mpire >= 2.10.2`
- `python-dotenv >= 1.0.0`
- `matplotlib >= 3.10.8`
- `tensorboard >= 2.19.0`

### Development
- `pytest >= 8.0.0`
- `ruff >= 0.5.0` (lint + format, runs as pre-commit hook)
- `mypy >= 1.10.0` (type checking, runs as pre-commit hook)
- `pre-commit >= 4.5.1`

## GPU Support

The project uses PyTorch with CUDA 12.4. For CPU-only use:

```bash
uv remove torch torchvision
uv add torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv sync
```

## License

MIT License — see LICENSE for details.

## Author

Victor Vinicius Gomes — UNICAMP
