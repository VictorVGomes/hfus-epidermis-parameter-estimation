"""Assemble a self-contained release bundle (models + results) for sharing.

Collects, into a single folder you can zip:

  * the three segmentation checkpoints (slimmed to inference weights by
    default — ~4x smaller — each next to the ``.hydra/config.yaml`` its
    preprocessing is read from);
  * the pre-trained biomarker regressors (models/regression/*.joblib);
  * the results (regression outputs, diagrams, training-curve plots),
    the validation summary and the method write-up;
  * the dataset splits, for reproduction.

The code itself stays in the repo — the release README explains how to
point the repo's scripts at this bundle.

Usage:
    uv run src/build_release.py                 # slim checkpoints
    uv run src/build_release.py --full          # full training checkpoints
    uv run src/build_release.py --out my_bundle
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from loguru import logger
from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parent.parent

# Keys kept when slimming a Lightning checkpoint to inference-only weights.
_SLIM_KEEP = {
    "state_dict",
    "hyper_parameters",
    "hparams_name",
    "pytorch-lightning_version",
    "epoch",
    "global_step",
    "datamodule_hyper_parameters",
    "datamodule_hparams_name",
}

# Result directories to copy: destination (in release) -> source (in repo).
_RESULTS = {
    "results/regression": "outputs/skin_regression",
    "results/diagrams": "outputs/diagrams",
    "results/training_curves": "outputs/training_curves/plots",
}
_DOCS = ["results_validation.md", "method.md"]
_SPLITS_SRC = "data/ultrassompele_splits"
_REGRESSORS_SRC = "models/regression"


def _copy_checkpoint(src: Path, dst_dir: Path, full: bool) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    hydra_src = src.parent / ".hydra" / "config.yaml"
    if not hydra_src.exists():
        raise FileNotFoundError(
            f"Missing {hydra_src} (needed for preprocessing)"
        )
    (dst_dir / ".hydra").mkdir(exist_ok=True)
    shutil.copy(hydra_src, dst_dir / ".hydra" / "config.yaml")

    if full:
        shutil.copy(src, dst_dir / "best.ckpt")
    else:
        ck = torch.load(src, map_location="cpu", weights_only=False)
        slim = {k: v for k, v in ck.items() if k in _SLIM_KEEP}
        torch.save(slim, dst_dir / "best.ckpt")
    size = (dst_dir / "best.ckpt").stat().st_size / 1e6
    logger.info(f"  {dst_dir.name}: {size:.0f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="release", help="output bundle directory")
    ap.add_argument(
        "--full",
        action="store_true",
        help="copy full checkpoints instead of slim inference ones",
    )
    args = ap.parse_args()

    release = ROOT / args.out
    if release.exists():
        shutil.rmtree(release)
    release.mkdir(parents=True)

    # ── Segmentation checkpoints (from the registry) ──────────────────
    registry = OmegaConf.load(ROOT / "conf" / "checkpoints" / "default.yaml")
    logger.info(f"Segmentation models ({'full' if args.full else 'slim'}):")
    for name, entry in registry.items():
        name = str(name)
        src = ROOT / entry.checkpoint
        if not src.exists():
            logger.warning(f"  {name}: checkpoint missing ({src}) — skipping")
            continue
        _copy_checkpoint(
            src, release / "models" / "segmentation" / name, args.full
        )

    # ── Regression bundles ────────────────────────────────────────────
    reg_src = ROOT / _REGRESSORS_SRC
    if reg_src.exists():
        shutil.copytree(reg_src, release / "models" / "regression")
        logger.info(
            f"Regressors → models/regression ({len(list(reg_src.glob('*.joblib')))} bundles)"
        )

    # ── Results + docs + splits ───────────────────────────────────────
    for dst, src in _RESULTS.items():
        s = ROOT / src
        if s.exists():
            shutil.copytree(s, release / dst)
            logger.info(f"Results → {dst}")
    for doc in _DOCS:
        s = ROOT / doc
        if s.exists():
            shutil.copy(s, release / "results" / doc)
    splits = ROOT / _SPLITS_SRC
    if splits.exists():
        shutil.copytree(splits, release / "data" / "ultrassompele_splits")

    logger.success(f"Release assembled → {release}")


if __name__ == "__main__":
    main()
