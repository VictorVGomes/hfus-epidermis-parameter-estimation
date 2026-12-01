"""Run the full biomarker pipeline for one chosen segmentation model.

Resolves ``model`` to a checkpoint via the ``checkpoints`` registry, runs
``src/segmentation/predict.py`` (segmentation + post-processing) over the dataset's
images, then ``src/regression/measure.py`` (feature extraction + regression) on the
resulting masks.  Both stages are the real Hydra apps, launched with
``uv run`` — this script only picks the model and threads the paths, so no
inference or regression code is duplicated.

Usage:
    uv run src/pipelines/run_regression_pipeline.py model=residual_unet
    uv run src/pipelines/run_regression_pipeline.py model=unet task=thickness
"""

from __future__ import annotations

from pathlib import Path

import hydra
from hydra.utils import get_original_cwd
from loguru import logger
from omegaconf import DictConfig

from src.pipelines.run_pipeline import _extra, _run


@hydra.main(
    config_path="../../conf",
    config_name="regression_pipeline",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    root = get_original_cwd()

    if cfg.model not in cfg.checkpoints:
        raise SystemExit(
            f"model='{cfg.model}' is not in the checkpoints registry: "
            f"{list(cfg.checkpoints)}"
        )
    checkpoint = cfg.checkpoints[cfg.model].checkpoint
    logger.info(f"Model '{cfg.model}' → checkpoint {checkpoint}")

    run_root = Path(cfg.run_root)
    predict_dir = run_root / "predict"
    postprocessed = predict_dir / "predictions" / "postprocessed"

    # Segmentation + post-processing
    _run(
        [
            "uv",
            "run",
            "src/segmentation/predict.py",
            f"checkpoint={checkpoint}",
            f"data.base_path={cfg.dataset.images.dir}",
            f"hydra.run.dir={predict_dir.as_posix()}",
            *_extra(cfg.predict_overrides),
        ],
        cwd=root,
        dry_run=False,
    )

    # Feature extraction + regression
    _run(
        [
            "uv",
            "run",
            "src/regression/measure.py",
            f"dataset={cfg.dataset.name}",
            f"dataset.predictions_dir={postprocessed.as_posix()}",
            f"task={cfg.task}",
            f"output_dir={cfg.measure_output_dir}",
            *_extra(cfg.measure_overrides),
        ],
        cwd=root,
        dry_run=False,
    )

    logger.success(
        f"Regression pipeline for '{cfg.model}' complete → "
        f"{cfg.measure_output_dir}"
    )


if __name__ == "__main__":
    main()
