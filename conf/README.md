# Configuration Documentation

All Hydra configuration files for the training and inference pipeline. Configs are composable: each YAML file can override or extend others via the `defaults:` list.

## Entry Points

| File | Purpose |
|------|---------|
| `train.yaml` | Default training (SegmentationModelsPyTorch backbone) |
| `train_attention_unet.yaml` | AttentionUNet, standard GPU |
| `train_residual_unet.yaml` | ResidualUNet, standard GPU |
| `train_large_gpu.yaml` | SegmentationModelsPyTorch, large GPU settings |
| `train_large_gpu_unet.yaml` | UNet, large GPU |
| `train_large_gpu_attention_unet.yaml` | AttentionUNet, large GPU |
| `train_large_gpu_residual_unet.yaml` | ResidualUNet, large GPU |
| `train_large_gpu_timm.yaml` | TIMM backbone, large GPU |
| `train_large_gpu_seg_model_pt.yaml` | SMP (DPT/UNet++/DeepLabV3), large GPU |
| `train_large_gpu_dinov3.yaml` | DINOv3, large GPU |
| `train_large_gpu_jepa.yaml` | JEPA, large GPU |
| `train_jepa.yaml` | JEPA, standard GPU |
| `train_dinov3.yaml` | DINOv3, standard GPU |
| `predict.yaml` | Inference on an image dataset (no GT) |
| `measure.yaml` | Biomarker regression from masks (per-dataset) |
| `pipeline.yaml` | End-to-end orchestrator (train→predict→measure→report) |
| `regression_pipeline.yaml` | Pick one of the 3 models → predict → measure |
| `fit_regressors.yaml` | Fit + persist the pre-trained Quantile regressors |
| `count_params.yaml` | Parameter counts for a model set |
| `extract_curves.yaml` | TensorBoard scalars → CSV |
| `plot_curves.yaml` | Training-curve figures from CSVs |
| `summarize_metrics.yaml` | Best-checkpoint metric summary |
| `make_diagrams.yaml` | Publication pipeline/architecture diagrams |

## Directory Structure

```
conf/
├── train.yaml                      # Default training entry point
├── train_*.yaml                    # Per-architecture entry points (13 total)
├── predict.yaml                    # Inference entry point
├── measure.yaml                    # Regression entry point
├── pipeline.yaml                   # End-to-end orchestrator entry point
├── count_params.yaml               # Reporting entry points ↓
├── extract_curves.yaml
├── plot_curves.yaml
├── summarize_metrics.yaml
├── make_diagrams.yaml
│
├── dataset/                        # Per-dataset regression configs (measure/pipeline)
│   ├── ultrassompele.yaml          # paths, columns, class map, id parsing, experiments
│   └── _template.yaml              # copy this to add a new dataset
│
├── reporting/                      # Analysis / figure configs
│   ├── curves/default.yaml         # runs, labels, checkpoint epochs, metrics
│   ├── params/default.yaml         # model set to count (Hydra `_target_`)
│   ├── metrics/default.yaml        # runs + monitor for the metric summary
│   └── diagrams/residual_unet.yaml # architecture stages, classes, preprocessing
│
├── training/
│   ├── default_training.yaml       # Trainer defaults (max_epochs, precision, seed)
│   ├── model/                      # Model architecture configs
│   │   ├── unet.yaml
│   │   ├── attention_unet.yaml
│   │   ├── residual_unet.yaml
│   │   ├── timm_model.yaml
│   │   ├── timm_model_large_gpu.yaml
│   │   ├── segmentation_model_pytorch.yaml
│   │   ├── seg_model_pt_large_gpu.yaml
│   │   ├── dinov3.yaml
│   │   ├── dinov3_large_gpu.yaml
│   │   └── jepa.yaml
│   ├── callbacks/                  # Training callbacks (8 variants)
│   │   ├── simple_callbacks.yaml        # SWA + EarlyStopping + ModelCheckpoint
│   │   ├── unet_callbacks.yaml
│   │   ├── attention_unet_callbacks.yaml
│   │   ├── residual_unet_callbacks.yaml
│   │   ├── timm_model_callbacks.yaml
│   │   ├── seg_model_pt_callbacks.yaml
│   │   ├── dinov3_callbacks.yaml
│   │   └── jepa_callbacks.yaml
│   ├── loss_function/
│   │   ├── default_loss.yaml           # Combined Dice + CrossEntropy
│   │   └── asymmetric_unified_focal.yaml
│   ├── optimizer/
│   │   └── default_optimizer.yaml      # AdamW
│   └── scheduler/
│       └── default_scheduler.yaml      # CosineAnnealingLR
│
├── data/
│   ├── default_datasets.yaml           # Transforms, augmentations, split paths
│   ├── dinov3_datasets.yaml
│   ├── jepa_datasets.yaml
│   ├── *_large_gpu.yaml variants
│   ├── lightning_datamodule/
│   │   ├── datamodule.yaml             # batch_size, num_workers
│   │   ├── large_gpu_datamodule.yaml
│   │   └── pretrained_gpu_datamodule.yaml
│   ├── cache/
│   │   └── default_cache.yaml          # cache_path, njobs
│   └── splits/
│       └── ultras_split.yaml           # Train/val/test indices
│
└── postprocessing/
    ├── default_postprocessing.yaml     # Pipeline + TTA settings
    └── method/                         # Individual post-processor configs
        ├── ConnectedComponentAnalysis.yaml
        ├── GaussianSmoothing.yaml
        ├── HoleFilling.yaml
        └── MorphologicalOperations.yaml
```

## Key Config Values

### Training defaults (`training/default_training.yaml`)

```yaml
seed: 42
precision: high
trainer:
  max_epochs: 1000
  accelerator: auto
  devices: auto
  accumulate_grad_batches: 3
  gradient_clip_val: 1
```

### Callbacks (`training/callbacks/simple_callbacks.yaml`)

```yaml
StochasticWeightAveraging:
  swa_lrs: 7.3e-3
PlateauSWATrigger:
  monitor: val/loss
  patience: 7          # activates SWA after 7 epochs without improvement
EarlyStopping:
  patience: 50
  monitor: val/loss
ModelCheckpoint:
  monitor: val/loss
  save_top_k: 1
  filename: best       # single file, overwritten on each improvement
```

### Post-processing pipeline (`postprocessing/default_postprocessing.yaml`)

```yaml
pipeline:
  - name: ConnectedComponentAnalysis   # remove blobs < 50 px
  - name: HoleFilling                  # fill internal holes
  - name: MorphologicalOperations      # closing, kernel=3
tta: false     # test-time augmentation (4× inference, ~+1-3% IoU) — disabled by default
save_images: true
```

## Usage Examples

### Train with default config

```bash
uv run src/segmentation/train.py
```

### Switch model architecture

```bash
uv run src/segmentation/train.py --config-name train_residual_unet
uv run src/segmentation/train.py --config-name train_large_gpu_jepa
```

### Override values at runtime

```bash
# Change batch size and learning rate
uv run src/segmentation/train.py \
  data.lightning_datamodule.batch_size=16 \
  training.optimizer.lr=1e-4

# Change number of epochs
uv run src/segmentation/train.py training.trainer.max_epochs=200

# Use a different loss
uv run src/segmentation/train.py training.loss_function=asymmetric_unified_focal
```

### Run inference on unlabelled data

```bash
uv run src/segmentation/predict.py checkpoint=outputs/2026-03-16/20-26-15/best.ckpt
```

Preprocessing (resize resolution, normalisation) is read automatically from `.hydra/config.yaml` saved alongside the checkpoint — the model always sees data processed identically to training.

### Estimate biomarkers (regression) for a dataset

```bash
# thickness + echogenicity from a run's post-processed masks
uv run src/regression/measure.py \
  dataset.predictions_dir=outputs/<run>/predictions/postprocessed

# a single experiment, on a different dataset
uv run src/regression/measure.py dataset=<name> task=thickness
```

Everything dataset-specific (image/mask/ground-truth paths, id parsing,
class-index layout, target columns and units) lives in
`conf/dataset/<name>.yaml`. To add a dataset, copy `conf/dataset/_template.yaml`.

### Run the whole pipeline end-to-end

```bash
# from an existing checkpoint: predict → measure
uv run src/pipelines/run_pipeline.py checkpoint=outputs/<run>/best.ckpt

# train a model first, then predict → measure → report:
uv run src/pipelines/run_pipeline.py stages.train=true train_config=train_residual_unet

# preview the stage commands without executing:
uv run src/pipelines/run_pipeline.py checkpoint=... dry_run=true
```

### Reporting / figures

```bash
uv run src/reporting/extract_curves.py       # TensorBoard scalars → outputs/training_curves/*.csv
uv run src/reporting/plot_curves.py          # → outputs/training_curves/plots/
uv run src/reporting/count_params.py         # parameter table
uv run src/reporting/summarize_metrics.py    # best-checkpoint metrics per run
uv run src/reporting/make_diagrams.py        # → outputs/diagrams/
```

The run set (versions, labels, checkpoint epochs) is defined once in
`conf/reporting/curves/default.yaml` and shared by extract + plot. The
architecture diagram is selected with `make_diagrams.py diagrams=<model>`;
its post-processing panel is generated from the real
`postprocessing/default_postprocessing.yaml`, so it never drifts.

## How Hydra Composes Configs

Each `train_*.yaml` file has a `defaults:` list that selects which sub-configs to load. At the top level:

```yaml
defaults:
  - data: default_datasets
  - training: default_training
  - postprocessing: default_postprocessing
  - _self_

training:
  defaults:
    - model: residual_unet       # overrides the default model
    - callbacks: residual_unet_callbacks
```

Values in `_self_` override any defaults. CLI overrides (dot notation) take the highest priority.
