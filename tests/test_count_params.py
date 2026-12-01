"""Test for src/reporting/count_params.py."""

from __future__ import annotations

from src.reporting.count_params import _count, main

from ._helpers import compose_cfg


def test_count_returns_totals() -> None:
    import torch.nn as nn

    total, trainable = _count(nn.Linear(4, 2))
    assert total == 10  # 4*2 weights + 2 bias
    assert trainable == 10


def test_main_prints_table(capsys) -> None:
    cfg = compose_cfg("count_params")
    main.__wrapped__(cfg)
    out = capsys.readouterr().out
    assert "Total params" in out
    # One row per configured model.
    labels = [m.label for m in cfg.params.models.values()]
    for label in labels:
        assert label in out
