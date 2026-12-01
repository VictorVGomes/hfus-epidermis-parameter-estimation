"""Predict on an unlabelled image dataset and save comparison images.

Loads a trained model checkpoint and runs inference on every image in the
configured dataset (no ground truth).  For each image three panels are
saved side-by-side:

    Input image  |  Raw prediction  |  Post-processed prediction

Raw and post-processed predictions are also saved as ``.npy`` files.

The heavy lifting (loading the checkpoint with its exact preprocessing,
running inference, post-processing) lives in ``src/segmentation/inference.py`` and is
shared with the Streamlit app and the regression pipeline.

Usage:
    uv run src/segmentation/predict.py checkpoint=/path/to/best.ckpt
    uv run src/segmentation/predict.py checkpoint=... data.base_path=data/ultrassompele
"""

from __future__ import annotations

from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from loguru import logger
import numpy as np
from omegaconf import DictConfig

from src.segmentation.inference import infer_folder, load_seg_model
from src.segmentation.postprocess import save_comparison_images


@hydra.main(config_path="../../conf", config_name="predict", version_base=None)
def main(cfg: DictConfig) -> None:
    checkpoint_path = Path(cfg.checkpoint)
    output_dir = Path(HydraConfig.get().runtime.output_dir) / "predictions"

    seg = load_seg_model(checkpoint_path)

    pipeline_cfg = cfg.postprocessing.get("pipeline", None)
    if pipeline_cfg:
        logger.info("Post-processing pipeline enabled.")

    logger.info(f"Running inference on '{cfg.data.base_path}'…")
    result = infer_folder(
        seg,
        base_path=cfg.data.base_path,
        pipeline_cfg=pipeline_cfg,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
    )
    logger.info(f"Dataset: {len(result.uids)} images")

    # ── Save raw predictions ──────────────────────────────────────────────
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for uid, pred in zip(result.uids, result.raw, strict=True):
        np.save(raw_dir / f"{uid}.npy", pred.numpy().astype(np.uint8))
    logger.info(f"Saved {len(result.uids)} raw predictions → {raw_dir}")

    # ── Save post-processed predictions ──────────────────────────────────
    pp_dir = output_dir / "postprocessed"
    pp_dir.mkdir(parents=True, exist_ok=True)
    for uid, pred in zip(result.uids, result.pp, strict=True):
        np.save(pp_dir / f"{uid}.npy", pred.numpy().astype(np.uint8))
    logger.info(
        f"Saved {len(result.uids)} post-processed predictions → {pp_dir}"
    )

    # ── Save comparison images ────────────────────────────────────────────
    save_comparison_images(
        result.x,
        None,
        result.raw,
        result.pp,
        output_dir / "images",
        seg.n_classes,
        labels=result.uids,
        norm_mean=seg.norm_mean,
        norm_std=seg.norm_std,
    )
    logger.success(f"Done. Predictions saved to {output_dir}")


if __name__ == "__main__":
    main()
