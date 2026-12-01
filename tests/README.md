# Tests

pytest suite covering data pipeline, models, and core functionality.

## Running Tests

```bash
# Run all tests
uv run pytest tests/ -v

# Run a specific file
uv run pytest tests/test_models.py -v

# Run tests matching a pattern
uv run pytest tests/ -k "lightning" -v
```

## Coverage Reports

```bash
# Terminal summary with missing lines
uv run pytest --cov=src tests/ --cov-report=term-missing -v

# HTML report (open htmlcov/index.html)
uv run pytest --cov=src tests/ --cov-report=html -v

# XML report for CI
uv run pytest --cov=src tests/ --cov-report=xml -v
```

## Test Structure

```
tests/
├── test_attention_unet.py           # AttentionUNet forward pass
├── test_augmentation.py             # Geometric augmentation transforms
├── test_augmentation_visualization.py
├── test_caching.py                  # SHA256-based cache system
├── test_datapair.py                 # DataPair loading and transforms
├── test_datasingleton.py            # DataSingleton (inference-only sample)
├── test_dataset.py                  # UltrasDataset
├── test_dinov3.py                   # DINOv3 architecture
├── test_factory.py                  # Model registry
├── test_jepa_ema_update.py          # JEPA EMA callback
├── test_lightning_dataloader.py     # SkinDataModule, UltrassompeleDataModule
├── test_lightning_model.py          # LightningModel training wrapper
├── test_loader.py                   # DataLoader orchestration
├── test_losses.py                   # Loss functions
├── test_main.py                     # train.py entry point
├── test_models.py                   # UNet, convolutional blocks
├── test_onehot.py                   # One-hot encoding transform
├── test_plateau_swa_trigger.py      # PlateauSWATrigger callback
├── test_postprocess.py              # Post-processing pipeline
├── test_postprocessing_operators.py # Individual postprocessing operators
├── test_residual_unet.py            # ResidualUNet architecture
├── test_resizer.py                  # ImageResizer transform
├── test_sam.py                      # SAM optimizer
├── test_saver.py                    # TensorImageSaver
├── test_single_channel_encoder.py   # SingleChannelEncoder transform
├── test_split.py                    # Train/val/test split utilities
├── test_train.py                    # Training pipeline integration
├── test_ultrassompele_dataset.py    # UltrassompeleDataset (inference-only)
└── test_utils.py                    # Callback/config/result utilities
```

## Conventions

- **pytest fixtures** for temporary files and directories
- **unittest.mock** for Hydra configs, Lightning Trainer, and external calls
- **parametrize** for testing multiple configs, models, and loss functions
- **torch.rand** for synthetic tensor inputs

## Adding Tests

1. Create `test_<module>.py` under `tests/`
2. Import the module under test and `pytest`
3. Use `@pytest.fixture` for setup/teardown
4. Run `uv run pytest --cov=src tests/<file>.py`

## Coverage Targets

| Module group | Target |
|-------------|--------|
| Data pipeline | >95% |
| Models | >90% |
| Core (train/postprocess/utils) | >80% |
| Overall | >85% |

## Pre-commit Hooks

Pre-commit runs ruff linting and formatting, plus mypy type-checking, on every commit — not the test suite. Run tests separately before committing:

```bash
uv run pytest tests/ -v
uv run pre-commit run --all-files
```
