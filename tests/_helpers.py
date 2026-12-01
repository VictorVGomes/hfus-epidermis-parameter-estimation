"""Shared test helpers for composing Hydra configs off-tree."""

from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, open_dict

_CONF_DIR = str(Path(__file__).resolve().parent.parent / "conf")


def compose_cfg(
    config_name: str, overrides: dict[str, str] | None = None
) -> DictConfig:
    """Compose an entry config and set string overrides post-hoc.

    Values are set with ``open_dict`` after composition so Windows paths
    (with ``:`` and ``\\``) don't trip Hydra's override grammar.
    """
    with initialize_config_dir(config_dir=_CONF_DIR, version_base=None):
        cfg = compose(config_name=config_name)
    if overrides:
        with open_dict(cfg):
            for dotted, value in overrides.items():
                node = cfg
                *parents, leaf = dotted.split(".")
                for p in parents:
                    node = node[p]
                node[leaf] = value
    return cfg
