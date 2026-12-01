"""Post-processing script for UNet model.

This module serves two purposes:

1. **Standalone CLI script** — load a checkpoint and run post-processing on
   the validation set, compute metrics, and save results.
2. **Library** — ``run_full_postprocessing`` is called directly from
   ``src/segmentation/train.py`` immediately after training so post-processing, metrics,
   and comparison images are generated in the same run.

Usage (standalone):
    python src/segmentation/postprocess.py checkpoint=/path/to/checkpoint.ckpt

Author:
    Victor Vinicus Gomes (UNICAMP)
"""

from pathlib import Path
from typing import Any, List

import matplotlib

matplotlib.use("Agg")  # non-interactive backend — safe for servers/CI
import hydra
import lightning as L
from loguru import logger
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn.functional as F
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassJaccardIndex,
)

from src.data.lightning_dataloader import SkinDataModule
from src.data.loader import DataLoader
from src.models.lightning_model import LightningModel
import src.models.postprocessing as postprocessors
from src.utils import (
    get_callbacks,
    save_validation_results,
    set_overall_configuration,
)

# ---------------------------------------------------------------------------
# Colour palette for mask visualisation
# ---------------------------------------------------------------------------

# One RGB colour per class — extend if n_classes > 3.
_CLASS_COLORS = np.array(
    [
        [20, 20, 20],  # 0 background:  near-black
        [30, 120, 255],  # 1 SLEB:        blue
        [255, 90, 30],  # 2 epidermis:   orange-red
    ],
    dtype=np.uint8,
)
_CLASS_NAMES = ["background", "SLEB", "Epidermis"]


def _color_palette(n_classes: int) -> np.ndarray:
    """Return (n_classes, 3) uint8 array.  Cycles if n_classes > 3."""
    palette = np.tile(_CLASS_COLORS, (n_classes // len(_CLASS_COLORS) + 1, 1))
    return palette[:n_classes]


# ---------------------------------------------------------------------------
# Single-method helpers (backward-compatible with standalone postprocess.py)
# ---------------------------------------------------------------------------


def get_postprocessor(cfg: DictConfig):
    """Return a single post-processor instance from config, or None.

    Args:
        cfg: Post-processing config with ``method.name`` / ``method.init``.

    Returns:
        Post-processor instance, or ``None`` if ``cfg.method`` is ``None``.
    """
    if cfg.method is None:
        return None
    method = getattr(postprocessors, cfg.method.name)(**cfg.method.init)
    return method


def apply_postprocessing(
    predictions: torch.Tensor,
    postprocessor,
    n_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Apply a single post-processor to class-index predictions.

    Args:
        predictions: Raw model predictions (B, H, W) — class indices.
        postprocessor: Post-processor with an ``apply(one_hot)`` method.
        n_classes: Number of classes.
        device: Target device.

    Returns:
        Post-processed predictions (B, H, W).
    """
    one_hot = torch.zeros(
        predictions.shape[0],
        n_classes,
        predictions.shape[1],
        predictions.shape[2],
        device=device,
    )
    one_hot.scatter_(1, predictions.unsqueeze(1), 1)
    processed = postprocessor.apply(one_hot)
    return torch.argmax(processed, dim=1)


# ---------------------------------------------------------------------------
# Pipeline (chain of post-processors)
# ---------------------------------------------------------------------------


def build_pipeline(pipeline_cfg) -> List:
    """Instantiate a list of post-processors from a config list.

    Each entry in ``pipeline_cfg`` must have ``name`` and ``init`` keys,
    matching the class name and constructor kwargs in
    ``src.models.postprocessing``.

    Args:
        pipeline_cfg: Iterable of dicts / DictConfigs with ``name`` / ``init``.

    Returns:
        List of post-processor instances.
    """
    pipeline = []
    for item in pipeline_cfg:
        # Accept both OmegaConf DictConfigs and plain dicts (item-access
        # works for both; attribute access would not for plain dicts).
        name = item["name"]
        init = item["init"] if "init" in item else None
        cls = getattr(postprocessors, name)
        init_args = dict(init) if init else {}
        pipeline.append(cls(**init_args))
    return pipeline


def apply_pipeline(
    predictions: torch.Tensor,
    pipeline: List,
    n_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Apply a sequence of post-processors to class-index predictions.

    The mask is converted to one-hot, run through each post-processor in
    order, then converted back to class indices via argmax.

    Args:
        predictions: Class-index predictions (B, H, W).
        pipeline: Ordered list of post-processor instances.
        n_classes: Number of classes.
        device: Target device.

    Returns:
        Post-processed class-index predictions (B, H, W).
    """
    if not pipeline:
        return predictions

    one_hot = torch.zeros(
        predictions.shape[0],
        n_classes,
        predictions.shape[1],
        predictions.shape[2],
        device=device,
        dtype=torch.float32,
    )
    one_hot.scatter_(1, predictions.long().unsqueeze(1), 1)

    for pp in pipeline:
        one_hot = pp.apply(one_hot)
        # HoleFilling / morphological ops on the background channel can set it
        # to 1 inside foreground regions (the interior is a "hole" in background).
        # Suppress background wherever any foreground channel is active so that
        # argmax always selects the correct foreground class.
        if one_hot.shape[1] > 1:
            fg_active = (one_hot[:, 1:, :, :] > 0.5).any(dim=1)  # (B, H, W)
            one_hot[:, 0, :, :][fg_active] = 0.0

    return torch.argmax(one_hot, dim=1)


# ---------------------------------------------------------------------------
# Test-Time Augmentation
# ---------------------------------------------------------------------------


def run_tta_inference(
    model: LightningModel,
    datamodule: SkinDataModule,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run TTA inference on the validation set.

    Applies four augmentations per image (identity, H-flip, V-flip, HV-flip),
    averages the softmax probabilities, then takes argmax.  Reverting the
    spatial transform before averaging keeps predictions spatially consistent.

    Args:
        model: Trained LightningModel in eval mode.
        datamodule: Configured and set-up SkinDataModule.

    Returns:
        Tuple of (preds, y, x) tensors, each concatenated across batches,
        all on CPU.
    """
    model.eval()
    device = next(model.parameters()).device

    all_preds, all_y, all_x = [], [], []

    loader = datamodule.val_dataloader()
    for batch in loader:
        x, y = batch
        x = x.to(device)

        with torch.no_grad():
            # Identity
            probs = F.softmax(model(x), dim=1)

            # Horizontal flip
            probs_h = F.softmax(model(torch.flip(x, dims=[-1])), dim=1)
            probs = probs + torch.flip(probs_h, dims=[-1])

            # Vertical flip
            probs_v = F.softmax(model(torch.flip(x, dims=[-2])), dim=1)
            probs = probs + torch.flip(probs_v, dims=[-2])

            # Both flips
            probs_hv = F.softmax(model(torch.flip(x, dims=[-1, -2])), dim=1)
            probs = probs + torch.flip(probs_hv, dims=[-1, -2])

            preds = (probs / 4.0).argmax(dim=1)

        y_class = y[:, 0, ...] if y.ndim == 4 else y
        all_preds.append(preds.cpu())
        all_y.append(y_class.cpu())
        all_x.append(x.cpu())

    return (
        torch.cat(all_preds),
        torch.cat(all_y),
        torch.cat(all_x),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    n_classes: int,
) -> dict:
    """Compute segmentation metrics for a set of predictions.

    Args:
        predictions: Predicted class indices (B, H, W).
        targets: Target class indices (B, H, W) or (B, 1, H, W) or
                 one-hot (B, C, H, W).
        n_classes: Number of classes.

    Returns:
        Dictionary with ``accuracy``, ``f1``, ``iou``, and per-class
        ``dice_class_<c>`` entries.
    """
    if targets.ndim == 4:
        if targets.shape[1] == 1:
            targets = targets.squeeze(1)
        elif targets.shape[1] == n_classes:
            targets = torch.argmax(targets, dim=1)
    predictions = predictions.long()
    targets = targets.long()

    accuracy_metric = MulticlassAccuracy(num_classes=n_classes)
    f1_metric = MulticlassF1Score(num_classes=n_classes)
    iou_metric = MulticlassJaccardIndex(num_classes=n_classes)
    accuracy_metric.update(predictions, targets)
    f1_metric.update(predictions, targets)
    iou_metric.update(predictions, targets)

    metrics = {
        "accuracy": accuracy_metric.compute().item(),
        "f1": f1_metric.compute().item(),
        "iou": iou_metric.compute().item(),
    }

    for c in range(n_classes):
        pred_c = (predictions == c).float()
        target_c = (targets == c).float()
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        metrics[f"dice_class_{c}"] = (2 * intersection / (union + 1e-8)).item()

    return metrics


# ---------------------------------------------------------------------------
# Visualisation — paired comparison images
# ---------------------------------------------------------------------------


def _colorize_mask(mask: np.ndarray, n_classes: int) -> np.ndarray:
    """Map integer class mask (H, W) to RGB image (H, W, 3)."""
    palette = _color_palette(n_classes)
    return palette[mask.clip(0, n_classes - 1)]  # type: ignore[no-any-return]


def _denorm_image(
    x: torch.Tensor, mean: float | None = None, std: float | None = None
) -> np.ndarray:
    """Convert a (C, H, W) image tensor to a (H, W) uint8 grayscale array.

    If the image was normalised (values outside [0, 1]), pass the matching
    mean and std to invert the normalisation before display.  For un-normalised
    inputs (current default pipeline) leave both as None.
    """
    img = x.float().cpu().mean(0)  # average across channels → (H, W)
    if mean is not None and std is not None:
        img = img * std + mean
    img = img.clamp(0.0, 1.0)
    return (img.numpy() * 255).astype(np.uint8)


def save_comparison_images(
    x: torch.Tensor,
    y: torch.Tensor | None,
    raw_preds: torch.Tensor,
    pp_preds: torch.Tensor,
    output_dir: Path,
    n_classes: int = 3,
    labels: list[str] | None = None,
    norm_mean: float | None = None,
    norm_std: float | None = None,
) -> None:
    """Save side-by-side comparison images for every sample.

    When ``y`` is provided the figure has four panels:
        Input image | Ground truth | Raw prediction | Post-processed prediction

    When ``y`` is ``None`` (no ground truth) the figure has three panels:
        Input image | Raw prediction | Post-processed prediction

    Args:
        x: Input images (N, C, H, W), normalised float.
        y: Ground-truth class indices (N, H, W), or ``None`` when unavailable.
        raw_preds: Model predictions before post-processing (N, H, W).
        pp_preds: Predictions after post-processing (N, H, W).
        output_dir: Directory to save PNG files.
        n_classes: Number of segmentation classes.
        labels: Optional list of filename stems (one per sample).  Falls back
            to ``sample_{i:04d}`` when ``None``.
        norm_mean: Per-channel normalisation mean used during inference.  When
            provided together with ``norm_std``, the input tensor is
            de-normalised before display so the grayscale image looks correct.
        norm_std: Per-channel normalisation std used during inference.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    palette = _color_palette(n_classes)
    class_labels = (
        _CLASS_NAMES[:n_classes]
        if n_classes <= len(_CLASS_NAMES)
        else [f"class_{c}" for c in range(n_classes)]
    )
    legend_patches = [
        mpatches.Patch(color=palette[c] / 255.0, label=class_labels[c])
        for c in range(n_classes)
    ]

    has_gt = y is not None
    n_panels = 4 if has_gt else 3
    figwidth = 4.5 * n_panels

    n = x.shape[0]
    for i in range(n):
        title = labels[i] if labels is not None else f"sample_{i:04d}"
        img_gray = _denorm_image(x[i], mean=norm_mean, std=norm_std)
        raw_rgb = _colorize_mask(
            raw_preds[i].cpu().numpy().astype(int), n_classes
        )
        pp_rgb = _colorize_mask(
            pp_preds[i].cpu().numpy().astype(int), n_classes
        )

        fig, axes = plt.subplots(1, n_panels, figsize=(figwidth, 5))
        fig.suptitle(title, fontsize=12)

        axes[0].imshow(img_gray, cmap="gray")
        axes[0].set_title("Input")
        axes[0].axis("off")

        col = 1
        if has_gt and y is not None:
            gt_rgb = _colorize_mask(y[i].cpu().numpy().astype(int), n_classes)
            axes[col].imshow(gt_rgb)
            axes[col].set_title("Ground Truth")
            axes[col].axis("off")
            col += 1

        axes[col].imshow(raw_rgb)
        axes[col].set_title("Raw Prediction")
        axes[col].axis("off")

        axes[col + 1].imshow(pp_rgb)
        axes[col + 1].set_title("Post-processed")
        axes[col + 1].axis("off")

        fig.legend(
            handles=legend_patches,
            loc="lower center",
            ncol=n_classes,
            fontsize=9,
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(output_dir / f"{title}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

    logger.info(f"Saved {n} comparison images → {output_dir}")


# ---------------------------------------------------------------------------
# Segmentation contour overlay — publication-quality figures
# ---------------------------------------------------------------------------

_EPID_COLOR = (255 / 255, 90 / 255, 30 / 255)  # orange-red — class 2 epidermis
_SLEB_COLOR = (30 / 255, 120 / 255, 255 / 255)  # blue       — class 1 SLEB

# rcParams applied to all publication plots in this module
_PUB_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
}


def save_contour_overlay_images(
    x: torch.Tensor,
    preds: torch.Tensor,
    output_dir: Path,
    labels: list[str] | None = None,
    norm_mean: float | None = None,
    norm_std: float | None = None,
) -> None:
    """Save publication-quality segmentation contour overlay images (300 DPI).

    Produces **two** PNG files per sample:

    * ``{label}_epidermis.png``  — raw image + epidermis (class 2) contour border.
    * ``{label}_epid_sleb.png``  — raw image + epidermis + SLEB (class 1) borders.

    The contour follows the exact shape of the predicted segmentation region.
    Epidermis is drawn with a solid orange-red line; SLEB with a dashed blue
    line so the two structures remain distinguishable in greyscale print.

    Args:
        x: Input images ``(N, C, H, W)``, normalised float.
        preds: Predicted class indices ``(N, H, W)``.
        output_dir: Directory to write PNG files into.
        labels: Filename stems (one per sample).  Defaults to
            ``sample_{i:04d}`` when ``None``.
        norm_mean: Normalisation mean used during inference; passed to
            :func:`_denorm_image` to invert normalisation before display.
        norm_std: Matching normalisation std.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    LW = 1.0  # contour line width (points)

    with plt.rc_context(_PUB_RC):
        n = x.shape[0]
        for i in range(n):
            stem = labels[i] if labels is not None else f"sample_{i:04d}"
            img = _denorm_image(x[i], mean=norm_mean, std=norm_std)
            mask = preds[i].cpu().numpy().astype(int)

            H, W = img.shape
            fig_w = max(4.0, W / 300)
            fig_h = max(4.0 * H / W, H / 300)

            epi_present = np.any(mask == 2)
            sleb_present = np.any(mask == 1)

            # ── Plot 1: epidermis contour ────────────────────────────────────
            fig1, ax1 = plt.subplots(figsize=(fig_w, fig_h))
            ax1.imshow(
                img, cmap="gray", vmin=0, vmax=255, interpolation="none"
            )
            ax1.axis("off")

            legend1: list[mpatches.Patch] = []
            if epi_present:
                ax1.contour(
                    (mask == 2).astype(float),
                    levels=[0.5],
                    colors=[_EPID_COLOR],
                    linewidths=[LW],
                    linestyles=["-"],
                )
                legend1.append(
                    mpatches.Patch(
                        facecolor=_EPID_COLOR,
                        edgecolor="none",
                        label="Epidermis",
                    )
                )

            ax1.set_title("Epidermis — Segmentation Border", pad=6)
            if legend1:
                ax1.legend(
                    handles=legend1,
                    loc="upper right",
                    fontsize=11,
                    framealpha=0.9,
                    edgecolor="#aaaaaa",
                    handlelength=1.2,
                )
            fig1.tight_layout(pad=0.3)
            fig1.savefig(
                output_dir / f"{stem}_epidermis.png",
                bbox_inches="tight",
                pad_inches=0.05,
            )
            plt.close(fig1)

            # ── Plot 2: epidermis + SLEB contours ───────────────────────────
            fig2, ax2 = plt.subplots(figsize=(fig_w, fig_h))
            ax2.imshow(
                img, cmap="gray", vmin=0, vmax=255, interpolation="none"
            )
            ax2.axis("off")

            legend2: list[mpatches.Patch] = []
            if sleb_present:
                ax2.contour(
                    (mask == 1).astype(float),
                    levels=[0.5],
                    colors=[_SLEB_COLOR],
                    linewidths=[LW],
                    linestyles=["--"],
                )
                legend2.append(
                    mpatches.Patch(
                        facecolor=_SLEB_COLOR, edgecolor="none", label="SLEB"
                    )
                )
            if epi_present:
                ax2.contour(
                    (mask == 2).astype(float),
                    levels=[0.5],
                    colors=[_EPID_COLOR],
                    linewidths=[LW],
                    linestyles=["-"],
                )
                legend2.append(
                    mpatches.Patch(
                        facecolor=_EPID_COLOR,
                        edgecolor="none",
                        label="Epidermis",
                    )
                )
            ax2.set_title("Epidermis & SLEB — Segmentation Borders", pad=6)
            if legend2:
                ax2.legend(
                    handles=legend2,
                    loc="upper right",
                    fontsize=11,
                    framealpha=0.9,
                    edgecolor="#aaaaaa",
                    handlelength=1.2,
                )
            fig2.tight_layout(pad=0.3)
            fig2.savefig(
                output_dir / f"{stem}_epid_sleb.png",
                bbox_inches="tight",
                pad_inches=0.05,
            )
            plt.close(fig2)

    logger.info(f"Saved {n * 2} contour overlay images → {output_dir}")


# ---------------------------------------------------------------------------
# Orchestrator called from train.py
# ---------------------------------------------------------------------------


def run_full_postprocessing(
    model: LightningModel,
    trainer: L.Trainer,
    datamodule: SkinDataModule,
    cfg: DictConfig,
    dirpath: Path,
) -> dict:
    """Run the full post-processing pipeline immediately after training.

    Steps:
        1. Collect validation predictions (with TTA if ``cfg.postprocessing.tta``
           is ``true``).
        2. Compute baseline metrics (no post-processing).
        3. Apply the post-processing chain from ``cfg.postprocessing.pipeline``.
        4. Compute post-processed metrics.
        5. Save side-by-side comparison images.
        6. Persist a JSON summary (baseline vs post-processed).

    Args:
        model: Best-checkpoint model (already loaded).
        trainer: Fitted Lightning Trainer.
        datamodule: Configured SkinDataModule.
        cfg: Full Hydra config (training + postprocessing sub-trees).
        dirpath: Run output directory (used to anchor saved files).

    Returns:
        Dict with ``baseline`` and ``postprocessed`` metric sub-dicts, and a
        ``delta`` sub-dict showing the improvement per metric.
    """
    pp_cfg = cfg.postprocessing
    n_classes = cfg.training.model.params.n_classes
    use_tta = bool(pp_cfg.get("tta", False))

    # ------------------------------------------------------------------
    # Collect predictions
    # ------------------------------------------------------------------
    if use_tta:
        logger.info(
            "Running TTA inference (4 passes: identity + H/V/HV flips)…"
        )
        all_preds, all_y, all_x = run_tta_inference(model, datamodule)
    else:
        logger.info("Running standard inference…")
        raw_outputs = trainer.predict(model=model, datamodule=datamodule)
        assert raw_outputs is not None
        all_preds = torch.cat([o["preds"].cpu() for o in raw_outputs])  # type: ignore[call-overload]
        all_y = torch.cat([o["y"].cpu() for o in raw_outputs])  # type: ignore[call-overload]
        all_x = torch.cat([o["x"].cpu() for o in raw_outputs])  # type: ignore[call-overload]

    device = all_preds.device

    # ------------------------------------------------------------------
    # Baseline metrics (no post-processing)
    # ------------------------------------------------------------------
    baseline_metrics = compute_metrics(all_preds, all_y, n_classes)
    logger.info("Baseline metrics (no post-processing):")
    for k, v in baseline_metrics.items():
        logger.info(
            f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}"
        )

    # ------------------------------------------------------------------
    # Apply post-processing pipeline
    # ------------------------------------------------------------------
    pipeline_cfg = pp_cfg.get("pipeline", None)
    if pipeline_cfg:
        logger.info("Building post-processing pipeline…")
        pipeline = build_pipeline(pipeline_cfg)
        logger.info(f"Pipeline: {[repr(p) for p in pipeline]}")
        pp_preds = apply_pipeline(all_preds, pipeline, n_classes, device)
    else:
        logger.info("No pipeline configured — skipping post-processing.")
        pp_preds = all_preds

    # ------------------------------------------------------------------
    # Post-processed metrics
    # ------------------------------------------------------------------
    pp_metrics = compute_metrics(pp_preds, all_y, n_classes)
    logger.info("Post-processed metrics:")
    for k, v in pp_metrics.items():
        logger.info(
            f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}"
        )

    # ------------------------------------------------------------------
    # Comparison images
    # ------------------------------------------------------------------
    if pp_cfg.get("save_images", True):
        images_dir = dirpath / "comparison_images"
        save_comparison_images(
            all_x, all_y, all_preds, pp_preds, images_dir, n_classes
        )

    # ------------------------------------------------------------------
    # Persist summary
    # ------------------------------------------------------------------
    delta = {
        k: round(pp_metrics[k] - baseline_metrics[k], 6)
        for k in baseline_metrics
        if isinstance(baseline_metrics[k], float)
    }
    summary = {
        "baseline": baseline_metrics,
        "postprocessed": pp_metrics,
        "delta": delta,
        "tta": use_tta,
        "pipeline": [repr(p) for p in (pipeline if pipeline_cfg else [])],
    }
    save_validation_results([summary], dirpath / "postprocessing_results")
    logger.success("Post-processing complete.")
    return summary


# ---------------------------------------------------------------------------
# Standalone CLI helpers (unchanged API)
# ---------------------------------------------------------------------------


def _find_training_config(checkpoint_path: Path) -> Path:
    """Find the Hydra config.yaml for the run that produced a checkpoint.

    Walks up the directory tree from the checkpoint file until it finds a
    ``.hydra/config.yaml``.  Hydra always writes this file to the run's
    output root, which may be several levels above the checkpoint (e.g.
    ``outputs/<date>/<time>/logs/lightning_logs/version_0/checkpoints/best.ckpt``
    → ``.hydra/config.yaml`` is at ``outputs/<date>/<time>/``).

    Args:
        checkpoint_path: Path to the model checkpoint (.ckpt file).

    Returns:
        Path to the ``.hydra/config.yaml`` for that training run.

    Raises:
        FileNotFoundError: If no ``.hydra/config.yaml`` is found anywhere
            above the checkpoint.
    """
    current = Path(checkpoint_path).resolve().parent
    while True:
        candidate = current / ".hydra" / "config.yaml"
        if candidate.is_file():
            return candidate
        parent = current.parent
        if parent == current:
            # Reached the filesystem root without finding the config.
            break
        current = parent
    raise FileNotFoundError(
        f"Could not find .hydra/config.yaml anywhere above {checkpoint_path}. "
        "Pass training_config= explicitly if the checkpoint is outside its "
        "original Hydra output directory."
    )


@hydra.main(config_path="../../conf", config_name="train", version_base=None)
def main(config: DictConfig) -> None:
    """Standalone post-processing entry point.

    Args:
        config: Hydra configuration.
    """
    checkpoint_path = Path(config.postprocessing.checkpoint)
    logger.info(f"Loading checkpoint: {checkpoint_path}")

    set_overall_configuration(config.training)

    training_config = OmegaConf.select(
        config.postprocessing, "training_config"
    )
    if training_config is not None:
        conf_path = Path(training_config)
    else:
        conf_path = _find_training_config(checkpoint_path)
    logger.info(f"Loading training config: {conf_path}")
    conf = OmegaConf.load(conf_path)

    model = LightningModel.load_from_checkpoint(
        checkpoint_path,
        conf=conf.training,
        weights_only=False,
    )

    dataloader = DataLoader(conf.data.datasets, **conf.data.cache)
    datamodule = SkinDataModule(
        dataloader=dataloader, **conf.data.lightning_datamodule
    )

    postprocessor = get_postprocessor(conf.postprocessing)

    if postprocessor is not None:
        logger.info(f"Using post-processor: {postprocessor}")
    else:
        logger.info("No post-processing enabled")

    logger.info("Running inference on validation set…")

    DIRPATH = Path(
        hydra.core.hydra_config.HydraConfig.get().runtime.output_dir  # type: ignore[attr-defined]
    )
    _callbacks = get_callbacks(config.training.callbacks, dirpath=DIRPATH)

    trainer = L.Trainer(callbacks=_callbacks, **conf.training.trainer)
    raw_predictions = trainer.predict(model=model, datamodule=datamodule)
    pred_list: list[torch.Tensor] = []
    y_list: list[torch.Tensor] = []

    for _predictions in raw_predictions:  # type: ignore[union-attr]
        pred_list.append(_predictions["preds"])  # type: ignore[call-overload]
        y_list.append(_predictions["y"])  # type: ignore[call-overload]

    preds_tensor = torch.concat(pred_list)
    y_tensor = torch.concat(y_list)
    results: dict[str, Any] = {
        "preds": preds_tensor,
        "y": y_tensor,
    }

    n_classes = conf.training.model.params.n_classes
    device = results["preds"].device

    if postprocessor is not None:
        logger.info("Applying post-processing to predictions…")
        results["preds"] = apply_postprocessing(
            results["preds"], postprocessor, n_classes, device
        )

    metrics = compute_metrics(
        results["preds"],
        results["y"],
        n_classes=n_classes,
    )
    metrics["postprocessing_method"] = (
        str(postprocessor) if postprocessor is not None else "none"
    )

    logger.info("Metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.4f}")
        else:
            logger.info(f"  {key}: {value}")

    output_dir = Path(config.postprocessing.output_dir)
    save_validation_results([metrics], output_dir)
    logger.success(f"Metrics saved to: {output_dir}")


if __name__ == "__main__":
    main()
