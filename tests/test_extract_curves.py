"""Test for src/reporting/extract_curves.py (TensorBoard scalars -> CSV)."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter

from src.reporting.extract_curves import main


def _write_events(logdir: Path) -> None:
    writer = SummaryWriter(log_dir=str(logdir))
    for step in range(4):
        writer.add_scalar("val/loss", 1.0 - 0.1 * step, step)
        writer.add_scalar("val/f1", 0.5 + 0.1 * step, step)
    writer.close()


def test_extract_writes_csv_and_skips_missing(tmp_path: Path) -> None:
    logdir = tmp_path / "run1"
    _write_events(logdir)
    csv_dir = tmp_path / "csv"

    cfg = OmegaConf.create(
        {
            "curves": {
                "csv_dir": str(csv_dir),
                "runs": {
                    "run1": {"log_dir": str(logdir)},
                    "missing": {"log_dir": str(tmp_path / "nope")},
                },
            }
        }
    )
    main.__wrapped__(cfg)

    assert (csv_dir / "run1__val_loss.csv").exists()
    assert (csv_dir / "run1__val_f1.csv").exists()
    # The missing run must be skipped silently (no CSVs written for it).
    assert not list(csv_dir.glob("missing__*.csv"))
