"""UNet Training with PyTorch Lightning"""

from pathlib import Path
import shutil

import hydra
import lightning as L
from loguru import logger
from omegaconf import DictConfig

from src.data.lightning_dataloader import SkinDataModule
from src.data.loader import DataLoader
from src.models.lightning_model import LightningModel
from src.segmentation.postprocess import run_full_postprocessing
from src.utils import (
    get_callbacks,
    save_validation_results,
    set_overall_configuration,
)


@hydra.main(config_path="../../conf", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    DIRPATH = Path(
        hydra.core.hydra_config.HydraConfig.get().runtime.output_dir  # type: ignore[attr-defined]
    )
    ###### configure model and callbacks #######
    model = LightningModel(cfg=cfg.training)
    _callbacks = get_callbacks(cfg.training.callbacks, dirpath=DIRPATH)
    ###### configure data loader #######
    dataloader = DataLoader(cfg.data.datasets, **cfg.data.cache)
    datamodule = SkinDataModule(
        dataloader=dataloader, **cfg.data.lightning_datamodule
    )
    ###### configure seed and model precision #######
    set_overall_configuration(cfg.training)
    ###### Training #######
    logger.info("Starting training...")
    trainer = L.Trainer(callbacks=_callbacks, **cfg.training.trainer)
    trainer.fit(model=model, datamodule=datamodule)
    logger.success("Training complete!")
    ###### Copy best checkpoint to Lightning log dir #######
    ckpt_cb = trainer.checkpoint_callback
    assert ckpt_cb is not None, "No checkpoint callback found"
    best_ckpt_src = Path(ckpt_cb.best_model_path)  # type: ignore[attr-defined]
    if trainer.logger is not None:
        lightning_log_dir = Path(trainer.logger.log_dir)  # type: ignore[arg-type]
        if best_ckpt_src.exists():
            shutil.copy(best_ckpt_src, lightning_log_dir / best_ckpt_src.name)
            logger.info(
                f"Best checkpoint copied to: {lightning_log_dir / best_ckpt_src.name}"
            )
    ###### Load trained model #######
    best_model = LightningModel.load_from_checkpoint(
        ckpt_cb.best_model_path,  # type: ignore[attr-defined]
        conf=cfg.training,
        weights_only=False,
    )
    logger.info(
        f"Best checkpoint: {ckpt_cb.best_model_path}"  # type: ignore[attr-defined]
    )
    # Evaluate on validation set
    results = trainer.validate(model=best_model, datamodule=datamodule)
    logger.info(f"Validation results: {results}")
    save_validation_results(results, savepath=DIRPATH)
    ###### Post-processing pipeline #######
    logger.info("Running post-processing pipeline...")
    try:
        pp_summary = run_full_postprocessing(
            model=best_model,
            trainer=trainer,
            datamodule=datamodule,
            cfg=cfg,
            dirpath=DIRPATH,
        )
        iou_delta = pp_summary["delta"].get("iou", 0.0)
        logger.info(
            f"Post-processing IoU delta: {iou_delta:+.4f}  "
            f"(baseline={pp_summary['baseline']['iou']:.4f}, "
            f"post-processed={pp_summary['postprocessed']['iou']:.4f})"
        )
    except Exception as exc:
        # Never let post-processing failure crash a finished training run.
        logger.warning(f"Post-processing pipeline failed: {exc}")


if __name__ == "__main__":
    main()
