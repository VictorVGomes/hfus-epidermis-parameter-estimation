"""Tests for src/reporting/plot_curves.py (CSV -> figures)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.reporting.plot_curves import _find_lr, _load, main

from ._helpers import compose_cfg

_METRICS = ("loss", "accuracy", "f1", "iou")


def _write_curve(csv_dir: Path, run: str, tag: str) -> None:
    df = pd.DataFrame({"step": [0, 1, 2, 3], "value": [1.0, 0.7, 0.5, 0.4]})
    df.to_csv(csv_dir / f"{run}__{tag}.csv", index=False)


def test_load_and_find_lr(tmp_path: Path) -> None:
    _write_curve(tmp_path, "unet", "train_loss")
    _write_curve(tmp_path, "unet", "lr-AdamW")
    assert _load(tmp_path, "unet", "train_loss") is not None
    assert _load(tmp_path, "unet", "missing") is None
    assert _find_lr(tmp_path, "unet") is not None
    assert _find_lr(tmp_path, "other") is None


def test_main_writes_plots(tmp_path: Path) -> None:
    csv_dir = tmp_path / "csv"
    plots_dir = tmp_path / "plots"
    csv_dir.mkdir()

    cfg = compose_cfg(
        "plot_curves",
        overrides={
            "curves.csv_dir": str(csv_dir),
            "curves.plots_dir": str(plots_dir),
        },
    )
    runs = list(cfg.curves.runs.keys())
    # Synthetic curves for every run + metric; LR only for the first run
    # (exercises both the found- and not-found LR branches).
    for i, run in enumerate(runs):
        for m in _METRICS:
            _write_curve(csv_dir, run, f"train_{m}")
            _write_curve(csv_dir, run, f"val_{m}")
        if i == 0:
            _write_curve(csv_dir, run, "lr-AdamW")

    main.__wrapped__(cfg)

    assert (plots_dir / "grand_panel__all_metrics.png").exists()
    assert (plots_dir / "comparison__loss.png").exists()
    assert (plots_dir / f"individual__{runs[0]}.png").exists()
    assert (plots_dir / "comparison__lr.png").exists()
