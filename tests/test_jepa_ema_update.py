"""Unit tests for src/models/callbacks/jepa_ema_update.py."""

from unittest.mock import MagicMock

from src.models.callbacks.jepa_ema_update import JEPAEMAUpdate


class TestJEPAEMAUpdate:
    """Tests for the JEPAEMAUpdate Lightning callback."""

    def _make_pl_module(self, has_method: bool = True):
        """Return a mock LightningModule whose .model may or may not have
        update_target_encoder."""
        pl_module = MagicMock()
        model = MagicMock()
        pl_module.model = model
        if has_method:
            model.update_target_encoder = MagicMock()
        else:
            # Ensure hasattr returns False for this attribute
            del model.update_target_encoder
        return pl_module

    # ------------------------------------------------------------------
    # Core behaviour
    # ------------------------------------------------------------------

    def test_calls_update_when_method_present(self):
        callback = JEPAEMAUpdate()
        pl_module = self._make_pl_module(has_method=True)

        callback.on_train_batch_end(
            trainer=MagicMock(),
            pl_module=pl_module,
            outputs=None,
            batch=None,
            batch_idx=0,
        )

        pl_module.model.update_target_encoder.assert_called_once()

    def test_no_op_when_method_absent(self):
        """Callback must be safe to include in non-JEPA training runs."""
        callback = JEPAEMAUpdate()
        pl_module = self._make_pl_module(has_method=False)

        # Should not raise AttributeError or any other exception
        callback.on_train_batch_end(
            trainer=MagicMock(),
            pl_module=pl_module,
            outputs=None,
            batch=None,
            batch_idx=0,
        )

    def test_called_once_per_batch(self):
        """Each on_train_batch_end call triggers exactly one EMA update."""
        callback = JEPAEMAUpdate()
        pl_module = self._make_pl_module(has_method=True)

        for _ in range(5):
            callback.on_train_batch_end(
                trainer=MagicMock(),
                pl_module=pl_module,
                outputs=None,
                batch=None,
                batch_idx=0,
            )

        assert pl_module.model.update_target_encoder.call_count == 5

    def test_batch_idx_does_not_affect_behaviour(self):
        """The callback should fire regardless of batch_idx value."""
        callback = JEPAEMAUpdate()
        pl_module = self._make_pl_module(has_method=True)

        for idx in [0, 1, 99, 1000]:
            callback.on_train_batch_end(
                trainer=MagicMock(),
                pl_module=pl_module,
                outputs=None,
                batch=None,
                batch_idx=idx,
            )

        assert pl_module.model.update_target_encoder.call_count == 4
