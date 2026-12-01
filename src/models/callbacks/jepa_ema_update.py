"""JEPAEMAUpdate — update the JEPA target encoder via EMA after every training step."""

import lightning as L


class JEPAEMAUpdate(L.Callback):
    """Update the JEPA target encoder via EMA after every training batch.

    Calls ``model.update_target_encoder()`` on ``pl_module.model`` when the
    method is present.  Safe to include in non-JEPA runs — the presence check
    makes it a no-op for any model that does not expose the method.
    """

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs,
        batch,
        batch_idx: int,
    ) -> None:
        model = pl_module.model
        if hasattr(model, "update_target_encoder"):
            model.update_target_encoder()  # type: ignore[operator]
