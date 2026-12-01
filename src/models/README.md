# Models

Neural network architectures, losses, optimizers, and callbacks for the skin ultrasound segmentation pipeline.

## Module Structure

```
src/models/
├── lightning_model.py          # LightningModule training wrapper
├── architectures/
│   ├── factory.py              # Model registry (@REG.register decorator)
│   ├── unet.py                 # UNet (encoder-decoder, skip connections)
│   ├── attention_unet.py       # UNet with attention gates on skip connections
│   ├── residual_unet.py        # UNet with residual blocks
│   ├── timm_model.py           # Any TIMM encoder + UNet decoder
│   ├── segmentation_model_pytorch.py  # SMP (DPT, UNet++, DeepLabV3, etc.)
│   ├── dinov3.py               # DINOv3 self-supervised backbone + head
│   └── jepa.py                 # JEPA (Joint Embedding Predictive Architecture)
├── convolutional.py            # Conv building blocks
├── base.py                     # RegularModel, ConnectedModel base classes
├── losses.py                   # Loss function instantiation
├── utils.py                    # Model/optimizer/scheduler instantiation
├── sam.py                      # SAM (Sharpness Aware Minimization) optimizer
├── postprocessing.py           # Per-class post-processing operators
└── callbacks/
    ├── plateau_swa_trigger.py  # Activate SWA on validation plateau
    └── jepa_ema_update.py      # EMA target-encoder update for JEPA
```

## LightningModel (`lightning_model.py`)

The `LightningModel` wraps any registered architecture in a PyTorch Lightning `LightningModule`, handling the training loop, metrics, and optimizer/scheduler setup.

```python
from src.models.lightning_model import LightningModel

# Instantiate from Hydra config
model = LightningModel(cfg=cfg.training)

# Load from checkpoint (for inference or validation)
model = LightningModel.load_from_checkpoint(
    "outputs/.../best.ckpt",
    conf=cfg.training,
    weights_only=False,
)
```

**Tracked metrics** (logged per epoch):
- `train/loss`, `val/loss`
- `val/accuracy`, `val/f1`, `val/iou`
- Per-class F1 for each segmentation class

**Optimizer support**: Adam, AdamW, SGD, SAM (Sharpness Aware Minimization). SAM requires two forward passes per step.

## Architectures

### UNet

Classic encoder-decoder with skip connections.

```
Input (3, H, W)
  → DoubleConv (64) ──────────────────────────────┐
  → DoubleDownConv (128) ──────────────────────┐  │
  → DoubleDownConv (256) ──────────────────┐   │  │
  → DoubleDownConv (512) ──────────────┐   │   │  │
  → DoubleDownConv (1024)              │   │   │   │
  → DoubleUpConv ←─────────────────────┘   │   │  │
  → DoubleUpConv ←─────────────────────────┘   │  │
  → DoubleUpConv ←─────────────────────────────┘  │
  → DoubleUpConv ←────────────────────────────────┘
  → Conv (n_classes)
```

Config key: `model: unet`

```yaml
# conf/training/model/unet.yaml
in_channels: 3
n_classes: 3
bilinear: true
```

### AttentionUNet

UNet with attention gates applied to skip connections before concatenation. Attention focuses the decoder on task-relevant spatial regions.

Config key: `model: attention_unet`

### ResidualUNet

UNet where the convolutional blocks use residual (identity shortcut) connections. Helps gradient flow in deeper networks.

Config key: `model: residual_unet`

### TimmModel

Uses any TIMM encoder (EfficientNet, ResNet, ConvNeXt, etc.) as the backbone, paired with a UNet-style decoder. Supports ImageNet-pretrained weights.

Config key: `model: timm_model` or `model: timm_model_large_gpu`

### SegmentationModelsPyTorch (SMP)

Wrapper around the `segmentation_models_pytorch` library. Supports DPT, UNet++, DeepLabV3+, and other architectures with ViT/CNN backbones. Default config uses `tu-vit_base_patch16_224` with ImageNet weights.

Config key: `model: segmentation_model_pytorch` or `model: seg_model_pt_large_gpu`

### DINOv3

Self-supervised DINOv3 backbone fine-tuned for segmentation. Supports layer-wise LR decay (LLRD) and configurable block unfreezing.

Config key: `model: dinov3` or `model: dinov3_large_gpu`

### JEPA

Joint Embedding Predictive Architecture. Trains a context encoder and a target encoder (updated via EMA) with a predictor network. The `JEPAEMAUpdate` callback handles the target encoder update each step. Includes an auxiliary prediction loss during training.

Config key: `model: jepa`

## Convolutional Building Blocks (`convolutional.py`)

| Block | Architecture | Notes |
|-------|-------------|-------|
| `Conv` | `Conv2d` | Single convolution, optional bias |
| `ConvLayer` | `Conv2d → BN → ReLU` | Standard building block |
| `DoubleConv` | `ConvLayer → ConvLayer` | Core UNet block |
| `DoubleDownConv` | `MaxPool(2) → DoubleConv` | Halves spatial dims |
| `DoubleUpConv` | `Upsample → DoubleConv` | Doubles spatial dims, concatenates skip |

## Losses (`losses.py`)

```yaml
# Combined Dice + CrossEntropy (default)
_target_: src.models.losses.CombinedLoss

# Asymmetric Unified Focal Loss
_target_: src.models.losses.AsymmetricUnifiedFocalLoss
gamma_focal: 2.0     # focusing parameter — 0 = no focusing, 2 = standard focal
gamma_tversky: 0.75  # tversky focusing
delta: 0.7           # weight for false negatives vs false positives
```

Loss is instantiated via `get_loss_fn()` from the `training.loss_function` config.

## Callbacks (`callbacks/`)

### PlateauSWATrigger

Activates Stochastic Weight Averaging after the validation loss stops improving.

```yaml
PlateauSWATrigger:
  monitor: val/loss
  patience: 7    # epochs without improvement before activating SWA
  mode: min
```

Works alongside PyTorch Lightning's `StochasticWeightAveraging` callback. SWA averages model weights over multiple steps to improve generalization.

### JEPAEMAUpdate

Updates the JEPA target encoder via exponential moving average of the context encoder after every training step:

```
target_params = ema_decay * target_params + (1 - ema_decay) * context_params
```

## Model Registry (`architectures/factory.py`)

Models are registered via a decorator and instantiated by name:

```python
from src.models.architectures.factory import REG

@REG.register("my_model")
class MyModel(nn.Module):
    ...

# Instantiation via utils
from src.models.utils import get_model
model = get_model(cfg.training.model)
```

## Weight Initialization

UNet supports explicit weight initialization:

```python
model.init_weights(init_type="kaiming_normal", nonlinearity="relu")
```

| Method | Recommended for |
|--------|----------------|
| `kaiming_normal` | ReLU networks (default) |
| `kaiming_uniform` | ReLU networks |
| `xavier_normal` | Tanh/sigmoid networks |
| `xavier_uniform` | Tanh/sigmoid networks |
| `orthogonal` | RNNs, ResNets |

Pretrained models (TIMM, SMP, DINOv3) use their own initialization from pretrained weights.
