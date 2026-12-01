"""PlateauSWATrigger — activate SWA when a metric stops improving."""

import lightning as L
from lightning.pytorch.callbacks import StochasticWeightAveraging
from loguru import logger


class PlateauSWATrigger(L.Callback):
    """Activate SWA when a monitored metric stops improving.

    Watches a metric every validation epoch.  Once the metric has not improved
    by more than ``min_delta`` for ``patience`` consecutive epochs, the
    ``StochasticWeightAveraging`` callback registered on the same trainer is
    triggered by overriding its ``_swa_epoch_start`` to the current epoch.

    This gives SWA a natural start point: the model has already converged as
    far as ordinary gradient descent can take it, so averaging begins exactly
    when additional gradient steps stop helping.

    Args:
        monitor: Metric name to watch (must be logged each validation epoch).
        patience: Number of epochs without improvement before SWA is triggered.
        mode: ``"min"`` or ``"max"`` — direction of improvement.
        min_delta: Minimum change to count as an improvement.
        verbose: If True, log trigger and wait-count events.

    Example config (simple_callbacks.yaml)::

        PlateauSWATrigger:
          monitor: "val/loss"
          patience: 10
          mode: min
    """

    def __init__(
        self,
        monitor: str = "val/loss",
        patience: int = 10,
        mode: str = "min",
        min_delta: float = 0.0,
        verbose: bool = True,
    ) -> None:
        super().__init__()
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.verbose = verbose

        self._best: float = float("inf") if mode == "min" else float("-inf")
        self._wait: int = 0
        self._triggered: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_improvement(self, current: float) -> bool:
        if self.mode == "min":
            return current < self._best - self.min_delta
        return current > self._best + self.min_delta

    def _find_swa(
        self, trainer: L.Trainer
    ) -> StochasticWeightAveraging | None:
        for cb in trainer.callbacks:  # type: ignore[attr-defined]
            if isinstance(cb, StochasticWeightAveraging):
                return cb
        return None

    # ------------------------------------------------------------------
    # Callback hooks
    # ------------------------------------------------------------------

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        if self._triggered:
            return

        raw = trainer.callback_metrics.get(self.monitor)
        if raw is None:
            return
        current = float(raw)

        if self._is_improvement(current):
            self._best = current
            self._wait = 0
        else:
            self._wait += 1
            if self.verbose:
                logger.debug(
                    f"PlateauSWATrigger: no improvement for {self._wait}/{self.patience} epochs "
                    f"({self.monitor}={current:.5f}, best={self._best:.5f})"
                )

        if self._wait < self.patience:
            return

        swa = self._find_swa(trainer)
        if swa is None:
            logger.warning(
                "PlateauSWATrigger: patience reached but no StochasticWeightAveraging "
                "callback found on the trainer — SWA will not be started."
            )
            self._triggered = True
            return

        if getattr(swa, "_initialized", False):
            logger.info(
                "PlateauSWATrigger: patience reached but SWA is already active — skipping."
            )
            self._triggered = True
            return

        # Activate SWA at the start of the *next* epoch.  Lightning's SWA
        # reads _swa_epoch_start inside on_train_epoch_start, so setting it
        # here (on_validation_epoch_end of the current epoch) is race-free.
        trigger_epoch = trainer.current_epoch + 1
        swa._swa_epoch_start = trigger_epoch
        self._triggered = True
        logger.info(
            f"PlateauSWATrigger: {self.monitor} plateaued for {self.patience} epochs "
            f"(best={self._best:.5f}).  SWA activated — will start at epoch {trigger_epoch}."
        )
