from functools import partial
from typing import Any, Callable

from omegaconf import DictConfig
from torch import optim
import torch.nn as nn

from src.models.architectures.factory import REG
from src.models.sam import SAM


def get_model(model_cfg: DictConfig) -> nn.Module:
    model_name: str = model_cfg.name
    try:
        model_cls: type[nn.Module] = REG[model_name]
    except KeyError as e:
        raise KeyError(
            f"Model {model_name} not registered. Make sure to register it using the ´factory´ module."
        ) from e
    return model_cls(**model_cfg.params)  # type: ignore[no-any-return]


def get_optimizer(optim_conf: DictConfig) -> Callable[..., Any]:
    """Return optimizer from torch.optim options, or SAM wrapping a base optimizer.

    For SAM, the config must supply ``base_optimizer`` (name of a ``torch.optim``
    class) and ``base_optimizer_params`` (its keyword arguments) alongside the
    SAM-specific keys ``rho`` and ``adaptive``.

    Args:
        optim_conf (DictConfig): Optimizer configs.

    Returns:
        optim.Optimizer: Optimizer (partial-applied, awaiting model parameters).
    """
    if optim_conf.name == "SAM":
        p = optim_conf.parameters
        base_cls = getattr(optim, p.base_optimizer)
        base_params = dict(p.base_optimizer_params)
        return partial(
            SAM,
            base_optimizer=base_cls,
            rho=p.rho,
            adaptive=p.get("adaptive", False),
            **base_params,
        )
    optimizer = partial(
        getattr(optim, optim_conf.name), **optim_conf.parameters
    )
    return optimizer


def get_lr_scheduler(
    scheduler_conf: DictConfig,
) -> Callable[..., Any]:
    """Return LR Scheduler from torch.optim.lr_scheduler options.

    Args:
        scheduler_conf (DictConfig): Scheduler configs.

    Returns:
        optim.lr_scheduler.LRScheduler: LR Scheduler.
    """
    if scheduler_conf.use_warmup:
        return partial(
            get_cosine_scheduler_with_warmup,
            **scheduler_conf.warmup_parameters,
        )
    scheduler = partial(
        getattr(optim.lr_scheduler, scheduler_conf.name),
        **scheduler_conf.parameters,
    )
    return scheduler


def get_cosine_scheduler_with_warmup(
    optimizer: optim.Optimizer,
    start_factor: float,
    end_factor: float,
    min_factor: float,
    num_warmup_steps: int,
    num_training_steps: int,
) -> optim.lr_scheduler.LRScheduler:
    """Get scheduler with warmup.

    Args:
        optimizer (optim.Optimizer): Optimizer.
        start_factor (float): Start learning rate.
        end_factor (float): End learning rate.
        min_factor (float): Min learning rate.
        num_warmup_steps (int): Amount of warmup steps.
        num_training_steps (int): Amount of training steps.

    Returns:
        optim.lr_scheduler.LRScheduler: Cosine LR scheduler with warmup.
    """
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=start_factor,
        end_factor=end_factor,
        total_iters=num_warmup_steps,
    )
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_training_steps - num_warmup_steps,
        eta_min=min_factor,
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[num_warmup_steps],
    )
    return scheduler
