"""Shared inference utilities: segmentation + biomarker regression.

This is the single place that knows how to (1) load a trained
segmentation checkpoint together with the exact preprocessing it was
trained with, (2) run it over a folder of images and post-process the
masks, and (3) apply the pre-trained biomarker regressors to a mask.

It is consumed by ``src/segmentation/predict.py`` (batch inference), ``src/app.py``
(the Streamlit demo) and ``src/regression/fit_regressors.py`` — so none of them
duplicate the model-loading / preprocessing logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import joblib
from loguru import logger
import numpy as np
from omegaconf import OmegaConf
import torch
from torch import Tensor

from src.data.lightning_dataloader import UltrassompeleDataModule
from src.models.lightning_model import LightningModel
from src.regression.measure import intensity_features, morphological_features
from src.segmentation.postprocess import (
    _find_training_config,
    apply_pipeline,
    build_pipeline,
)


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Segmentation model ────────────────────────────────────────────────


@dataclass
class SegModel:
    """A loaded segmentation model plus the preprocessing it expects."""

    model: LightningModel
    device: torch.device
    n_classes: int
    transforms: list[dict]
    augmentations: list[dict]
    norm_mean: float | None
    norm_std: float | None


def load_seg_model(
    checkpoint_path: str | Path, device: torch.device | None = None
) -> SegModel:
    """Load a checkpoint and the resize/normalisation it was trained with.

    Preprocessing is read from the ``.hydra/config.yaml`` saved next to the
    checkpoint, so inference always matches training exactly.
    """
    checkpoint_path = Path(checkpoint_path)
    device = device or default_device()

    conf_path = _find_training_config(checkpoint_path)
    training_conf = OmegaConf.load(conf_path)

    model = LightningModel.load_from_checkpoint(
        checkpoint_path, conf=training_conf.training, weights_only=False
    )
    model.eval().to(device)

    train_ds_cfg = training_conf.data.datasets.train

    resize_entry = next(
        (t for t in train_ds_cfg.transforms if t.name == "resize"), None
    )
    if resize_entry is None:
        raise ValueError("No 'resize' transform in training config.")
    transforms = cast(
        "list[dict[Any, Any]]",
        [OmegaConf.to_container(resize_entry, resolve=True)],
    )

    raw_aug: Any = OmegaConf.to_container(
        train_ds_cfg.get("augmentations", []), resolve=True
    )
    aug_list = raw_aug if isinstance(raw_aug, list) else []
    augmentations = [a for a in aug_list if a.get("name") == "normalize"]

    norm_mean = norm_std = None
    if augmentations:
        init = augmentations[0].get("init_args", {})
        mv, sv = init.get("mean"), init.get("std")
        norm_mean = (
            float(mv[0])
            if isinstance(mv, list)
            else (float(mv) if mv is not None else None)
        )
        norm_std = (
            float(sv[0])
            if isinstance(sv, list)
            else (float(sv) if sv is not None else None)
        )

    n_classes = int(training_conf.training.model.params.n_classes)
    logger.info(
        f"Loaded {checkpoint_path.name}: {n_classes} classes, device={device}"
    )
    return SegModel(
        model=model,
        device=device,
        n_classes=n_classes,
        transforms=transforms,
        augmentations=augmentations,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )


@dataclass
class InferenceResult:
    """Per-image inference outputs for a whole folder."""

    uids: list[str]
    x: Tensor  # (N, C, H, W) preprocessed (normalised) input
    raw: Tensor  # (N, H, W) argmax masks
    pp: Tensor  # (N, H, W) post-processed masks


def infer_folder(
    seg: SegModel,
    base_path: str | Path,
    pipeline_cfg: Any = None,
    batch_size: int = 8,
    num_workers: int = 0,
) -> InferenceResult:
    """Run segmentation + post-processing over every image in *base_path*."""
    datamodule = UltrassompeleDataModule(
        base_path=str(base_path),
        transforms=seg.transforms,
        augmentations=seg.augmentations,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    datamodule.setup()

    x_batches: list[Tensor] = []
    pred_batches: list[Tensor] = []
    uids: list[str] = []

    with torch.no_grad():
        for x_batch, uid_batch in datamodule.predict_dataloader():
            x_batch = x_batch.to(seg.device)
            preds = seg.model(x_batch).argmax(dim=1).cpu()
            x_batches.append(x_batch.cpu())
            pred_batches.append(preds)
            uids.extend(uid_batch)

    all_x = torch.cat(x_batches)
    all_preds = torch.cat(pred_batches)

    pipeline = build_pipeline(pipeline_cfg) if pipeline_cfg else []
    pp = (
        apply_pipeline(all_preds, pipeline, seg.n_classes, torch.device("cpu"))
        if pipeline
        else all_preds
    )
    return InferenceResult(uids=uids, x=all_x, raw=all_preds, pp=pp)


# ── Feature extraction (dispatch to the measure.py extractors) ─────────


def extract_features(
    mask: np.ndarray,
    gray: np.ndarray | None,
    feature_set: str,
    layer_id: int,
    classes: dict[str, int],
    layer_name: str = "layer",
) -> dict[str, float]:
    """Extract the feature set required by one biomarker experiment."""
    if feature_set == "morphological":
        return morphological_features(mask, layer_id, layer_name)
    if feature_set == "intensity":
        if gray is None:
            raise ValueError("intensity features need the grayscale image.")
        return intensity_features(
            gray,
            mask,
            layer_id,
            classes.get("sleb"),
            classes.get("background"),
        )
    raise ValueError(f"Unknown feature_set: {feature_set}")


# ── Pre-trained biomarker regressors ──────────────────────────────────


def load_regressor_bundle(path: str | Path) -> dict:
    """Load a persisted regressor bundle (see src/regression/fit_regressors.py)."""
    bundle: dict = joblib.load(Path(path))
    return bundle


def predict_biomarker(features: dict[str, float], bundle: dict) -> float:
    """Apply a persisted bundle (selected cols + scaler + model) to features."""
    cols = bundle["selected_cols"]
    x = np.array([[features[c] for c in cols]], dtype=float)
    x = bundle["scaler"].transform(x)
    return float(np.asarray(bundle["model"].predict(x)).ravel()[0])
