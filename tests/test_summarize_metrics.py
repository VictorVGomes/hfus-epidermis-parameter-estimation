"""Test for src/reporting/summarize_metrics.py."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter

from src.reporting.summarize_metrics import main


def _write_events(logdir: Path, include_monitor: bool = True) -> None:
    writer = SummaryWriter(log_dir=str(logdir))
    for step in range(4):
        if include_monitor:
            writer.add_scalar("val/loss", 1.0 - 0.1 * step, step)
        writer.add_scalar("val/f1", 0.5 + 0.1 * step, step)
    writer.close()


def test_summarize_reports_best(tmp_path: Path, capsys) -> None:
    good = tmp_path / "good"
    no_monitor = tmp_path / "no_monitor"
    _write_events(good, include_monitor=True)
    _write_events(no_monitor, include_monitor=False)

    cfg = OmegaConf.create(
        {
            "metrics": {
                "monitor": "val/loss",
                "mode": "min",
                # val/iou is never logged -> exercises the "not logged" branch.
                "metrics_of_interest": ["val/loss", "val/f1", "val/iou"],
                "runs": {
                    "good": {
                        "log_dir": str(good),
                        "label": "Good run",
                        "notes": "a note",
                    },
                    "no_monitor": {"log_dir": str(no_monitor), "label": "NM"},
                    "missing": {"log_dir": str(tmp_path / "nope")},
                },
            }
        }
    )
    main.__wrapped__(cfg)

    out = capsys.readouterr().out
    assert "Good run" in out
    assert "Best step" in out
    assert "val/f1 @ best step" in out
    assert "val/iou: not logged" in out
