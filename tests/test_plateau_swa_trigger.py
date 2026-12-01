"""Unit tests for PlateauSWATrigger callback."""

from unittest.mock import MagicMock

import lightning as L
from lightning.pytorch.callbacks import StochasticWeightAveraging
import pytest

from src.models.callbacks import PlateauSWATrigger


def _make_trainer(
    metric_value: float, current_epoch: int = 5, swa_initialized: bool = False
):
    """Build a minimal mock trainer with one SWA callback."""
    swa = MagicMock(spec=StochasticWeightAveraging)
    swa._initialized = swa_initialized
    swa._swa_epoch_start = 1.0  # disabled by default

    trainer = MagicMock(spec=L.Trainer)
    trainer.current_epoch = current_epoch
    trainer.callback_metrics = {"val/loss": metric_value}
    trainer.callbacks = [swa]
    return trainer, swa


class TestPlateauSWATrigger:
    def test_no_trigger_before_patience(self):
        cb = PlateauSWATrigger(patience=3)
        trainer, swa = _make_trainer(0.5)
        pl = MagicMock()

        # Two calls without improvement — should not trigger yet
        cb.on_validation_epoch_end(trainer, pl)
        cb.on_validation_epoch_end(trainer, pl)
        assert not cb._triggered
        assert swa._swa_epoch_start == 1.0

    def test_trigger_after_patience(self):
        cb = PlateauSWATrigger(patience=3)
        trainer, swa = _make_trainer(0.5, current_epoch=10)
        pl = MagicMock()

        # First call establishes best=0.5 (counts as improvement); then 3
        # consecutive non-improving calls exhaust patience and fire the trigger.
        for _ in range(4):
            cb.on_validation_epoch_end(trainer, pl)

        assert cb._triggered
        assert swa._swa_epoch_start == 11  # current_epoch + 1

    def test_reset_wait_on_improvement(self):
        cb = PlateauSWATrigger(patience=3)
        pl = MagicMock()

        trainer, swa = _make_trainer(0.5)
        cb.on_validation_epoch_end(trainer, pl)  # wait=1
        cb.on_validation_epoch_end(trainer, pl)  # wait=2

        # Improvement resets counter
        trainer2, swa2 = _make_trainer(0.3)
        trainer2.callbacks = [swa]
        cb.on_validation_epoch_end(trainer2, pl)  # improvement → wait=0

        assert cb._wait == 0
        assert not cb._triggered

    def test_skips_if_already_triggered(self):
        cb = PlateauSWATrigger(patience=1)
        trainer, swa = _make_trainer(0.5)
        pl = MagicMock()

        # First call: sets best (improvement) — no trigger yet.
        # Second call: wait=1 >= patience=1 — triggers and sets _swa_epoch_start.
        cb.on_validation_epoch_end(trainer, pl)
        cb.on_validation_epoch_end(trainer, pl)
        first_epoch = swa._swa_epoch_start  # captured after trigger

        # Third call must be a no-op (_triggered is True)
        cb.on_validation_epoch_end(trainer, pl)
        assert swa._swa_epoch_start == first_epoch

    def test_skips_if_swa_already_initialized(self):
        cb = PlateauSWATrigger(patience=1)
        trainer, swa = _make_trainer(0.5, swa_initialized=True)
        pl = MagicMock()

        # Need 2 calls: first sets baseline, second hits patience and detects SWA active.
        cb.on_validation_epoch_end(trainer, pl)
        cb.on_validation_epoch_end(trainer, pl)
        assert cb._triggered
        # _swa_epoch_start must not have been changed (SWA already active)
        assert swa._swa_epoch_start == 1.0

    def test_warns_if_no_swa_callback(self):
        cb = PlateauSWATrigger(patience=1)
        trainer = MagicMock(spec=L.Trainer)
        trainer.current_epoch = 5
        trainer.callback_metrics = {"val/loss": 0.5}
        trainer.callbacks = []  # no SWA
        pl = MagicMock()

        # First call: baseline set. Second call: patience reached, warns and sets _triggered.
        cb.on_validation_epoch_end(trainer, pl)
        cb.on_validation_epoch_end(trainer, pl)
        assert cb._triggered  # marked done to avoid repeated warnings

    def test_mode_max(self):
        cb = PlateauSWATrigger(patience=2, monitor="val/iou", mode="max")
        trainer, swa = _make_trainer(0.0, current_epoch=3)
        trainer.callback_metrics = {"val/iou": 0.7}
        pl = MagicMock()

        cb.on_validation_epoch_end(trainer, pl)  # improvement (0.7 > -inf)
        cb.on_validation_epoch_end(trainer, pl)  # no improvement, wait=1
        cb.on_validation_epoch_end(trainer, pl)  # wait=2 → trigger
        assert cb._triggered
        assert swa._swa_epoch_start == 4

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            PlateauSWATrigger(mode="invalid")

    def test_metric_missing_is_noop(self):
        cb = PlateauSWATrigger(patience=1)
        trainer = MagicMock(spec=L.Trainer)
        trainer.callback_metrics = {}  # metric not logged yet
        trainer.callbacks = []
        pl = MagicMock()

        cb.on_validation_epoch_end(trainer, pl)
        assert not cb._triggered
        assert cb._wait == 0
