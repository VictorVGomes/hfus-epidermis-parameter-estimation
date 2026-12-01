"""End-to-end pipeline orchestrator.

Runs the configured stages in order — ``train -> predict -> measure ->
report`` — for one dataset, threading each stage's outputs into the next
through deterministic run directories.  Every stage is a standalone Hydra
app launched with ``uv run``; this script only wires them together and is
fully driven by ``conf/pipeline.yaml`` (nothing dataset-specific here).

Usage:
    uv run src/pipelines/run_pipeline.py checkpoint=outputs/<run>/best.ckpt
    uv run src/pipelines/run_pipeline.py dataset=<name> stages.train=true
    uv run src/pipelines/run_pipeline.py checkpoint=... dry_run=true
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import hydra
from hydra.utils import get_original_cwd
from loguru import logger
from omegaconf import DictConfig, OmegaConf


def _run(cmd: list[str], cwd: str, dry_run: bool) -> None:
    """Run one stage command (or just print it in dry-run mode)."""
    printable = " ".join(cmd)
    logger.info(f"$ {printable}")
    if dry_run:
        return
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        raise RuntimeError(
            f"Stage failed (exit {result.returncode}): {printable}"
        )


def _extra(overrides: object) -> list[str]:
    """Coerce a config override list into plain strings."""
    items = OmegaConf.to_container(overrides, resolve=True) or []
    return [str(x) for x in items]  # type: ignore[union-attr]


@hydra.main(
    config_path="../../conf", config_name="pipeline", version_base=None
)
def main(cfg: DictConfig) -> None:
    root = get_original_cwd()
    dry = bool(cfg.dry_run)
    run_root = Path(cfg.run_root)
    images_dir = str(cfg.dataset.images.dir)

    checkpoint = cfg.checkpoint

    if cfg.stages.train:
        train_dir = run_root / "train"
        _run(
            [
                "uv",
                "run",
                "src/segmentation/train.py",
                "--config-name",
                str(cfg.train_config),
                f"hydra.run.dir={train_dir.as_posix()}",
                *_extra(cfg.train_overrides),
            ],
            cwd=root,
            dry_run=dry,
        )
        # train.py saves the best checkpoint as <run_dir>/best.ckpt
        checkpoint = (train_dir / "best.ckpt").as_posix()
        logger.info(f"Training produced checkpoint: {checkpoint}")

    predict_dir = run_root / "predict"
    postprocessed = predict_dir / "predictions" / "postprocessed"
    if cfg.stages.predict:
        if checkpoint is None:
            raise ValueError(
                "predict stage needs a checkpoint — pass checkpoint=... "
                "or enable stages.train."
            )
        _run(
            [
                "uv",
                "run",
                "src/segmentation/predict.py",
                f"checkpoint={checkpoint}",
                f"data.base_path={images_dir}",
                f"hydra.run.dir={predict_dir.as_posix()}",
                *_extra(cfg.predict_overrides),
            ],
            cwd=root,
            dry_run=dry,
        )

    if cfg.stages.measure:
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
            dry_run=dry,
        )

    if cfg.stages.report:
        for script in (
            "src/reporting/extract_curves.py",
            "src/reporting/plot_curves.py",
            "src/reporting/count_params.py",
            "src/reporting/summarize_metrics.py",
            "src/reporting/make_diagrams.py",
        ):
            _run(["uv", "run", script], cwd=root, dry_run=dry)

    logger.success("Pipeline complete.")


if __name__ == "__main__":
    main()
