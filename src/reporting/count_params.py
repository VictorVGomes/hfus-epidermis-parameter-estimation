"""Count total / trainable parameters for a configured set of models.

Each model in ``conf/reporting/params`` is instantiated via Hydra
(`_target_` + kwargs) and its parameter counts are printed as a table.
No architecture is hardcoded.

Usage:
    uv run src/reporting/count_params.py
"""

from __future__ import annotations

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
import torch


def _count(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@hydra.main(
    config_path="../../conf", config_name="count_params", version_base=None
)
def main(cfg: DictConfig) -> None:
    print(f"{'Model':<25} {'Total params':>15} {'Trainable':>15}")
    print("-" * 57)
    for entry in cfg.params.models.values():
        model = instantiate(entry.model)
        total, trainable = _count(model)
        label = entry.get("label", type(model).__name__)
        print(f"{label:<25} {total:>15,} {trainable:>15,}")


if __name__ == "__main__":
    main()
