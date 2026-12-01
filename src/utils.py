"""Utility function for src"""

from collections.abc import Mapping
from datetime import datetime as dt
import json
from pathlib import Path
from typing import Any

import lightning as L
import lightning.pytorch.callbacks as callbacks
from loguru import logger
from omegaconf import DictConfig
from torch import set_float32_matmul_precision

from src.models.callbacks.jepa_ema_update import JEPAEMAUpdate
from src.models.callbacks.plateau_swa_trigger import PlateauSWATrigger

CUSTOM_CALLBACKS = {
    "JEPAEMAUpdate": JEPAEMAUpdate,
    "PlateauSWATrigger": PlateauSWATrigger,
}


def get_callbacks(callback_conf: DictConfig, dirpath: str | Path) -> list:
    """Return relevant callbacks based on config file.

    Args:
        callback_conf (DictConfig): Callback configs.
        dirpath (str | Path): Dirpath.

    Returns:
        list: Callbacks
    """
    _callbacks = []
    for _cb_key, params in callback_conf.items():
        _callback = str(_cb_key)
        # Check if it's a custom callback
        if _callback in CUSTOM_CALLBACKS:
            callback_class = CUSTOM_CALLBACKS[_callback]
            _callbacks.append(callback_class(**params))
        # Handle ModelCheckpoint specially to set output directory
        elif _callback == "ModelCheckpoint":
            _callbacks.append(
                getattr(callbacks, _callback)(
                    dirpath=dirpath,
                    **params,
                )
            )
        else:
            _callbacks.append(getattr(callbacks, _callback)(**params))
    return _callbacks


def set_overall_configuration(conf: DictConfig) -> None:
    """Set up overall configurations for model training.

    Args:
        conf (DictConfig): Seed and precision.
    """
    logger.info(
        f"Setting up seed ({conf.seed}) and matmul precision ({conf.precision})."
    )
    L.seed_everything(conf.seed)
    set_float32_matmul_precision(conf.precision)


def save_validation_results(
    results: list[Mapping[str, Any]], savepath: Path
) -> None:
    """Save validation results.

    Args:
        results: Output of lightning.Trainer.validate() or a list of metric dicts.
        savepath: Path to save results.
    """
    savepath.mkdir(exist_ok=True, parents=True)
    for i, result in enumerate(results):
        with open(
            savepath
            / f"validation_results_{i}_{dt.now().strftime('%d-%m-%Y_%M-%S-%f')}.json",
            "w",
        ) as f:
            json.dump(result, f)
