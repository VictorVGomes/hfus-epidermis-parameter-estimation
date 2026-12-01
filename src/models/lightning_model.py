"""Lighting model class."""

import lightning as L
from omegaconf import DictConfig
from torch import Tensor
from torchmetrics import MeanMetric
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassJaccardIndex,
)

from src.models.losses import get_loss_fn
from src.models.sam import SAM
from src.models.utils import (
    get_lr_scheduler,
    get_model,
    get_optimizer,
)


class LightningModel(L.LightningModule):
    """PyTorch Lightning module for UNet training."""

    def __init__(self, cfg: DictConfig):
        """Initialize the Lightning UNet module.

        Args:
        cfg (DictConfig): Config file with relevant information for model training.
        """
        super().__init__()
        self.save_hyperparameters()
        self.cfg = cfg
        n_classes = cfg.model.params.n_classes

        self.model = get_model(cfg.model)

        if hasattr(self.model, "init_weights"):
            self.model.init_weights()  # type: ignore[operator]

        self.criterion = get_loss_fn(
            loss_name=cfg.loss_function.name,
            num_classes=n_classes,
            **cfg.loss_function.kwargs,
        )

        # SAM requires manual optimisation (two forward-backward passes per step).
        self._use_sam = cfg.optimizer.name == "SAM"
        self.automatic_optimization = not self._use_sam

        # Metrics
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self._best_val_iou: float = 0.0
        self.train_accuracy = MulticlassAccuracy(num_classes=n_classes)
        self.train_f1 = MulticlassF1Score(num_classes=n_classes)
        self.train_iou = MulticlassJaccardIndex(num_classes=n_classes)
        self.val_accuracy = MulticlassAccuracy(num_classes=n_classes)
        self.val_f1 = MulticlassF1Score(num_classes=n_classes)
        self.val_iou = MulticlassJaccardIndex(num_classes=n_classes)
        self.val_per_class_f1 = MulticlassF1Score(
            num_classes=n_classes, average="none"
        )

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, channels, height, width).

        Returns:
            Logits tensor of shape (batch, n_classes, height, width).
        """
        return self.model(x)  # type: ignore[no-any-return]

    def _common_step(
        self, batch: tuple[Tensor, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Common computation for both training and validation.

        Args:
            batch: Tuple of (inputs, targets).

        Returns:
            Loss value.
        """
        logits = self(batch[0])
        preds = logits.argmax(dim=1)
        loss = self.criterion(logits, batch[1])
        # Add auxiliary loss when the model provides one (e.g. JEPA predictor loss).
        # Models set auxiliary_loss to None outside of training forwards, so
        # validation steps are unaffected.
        aux = getattr(self.model, "auxiliary_loss", None)
        if aux is not None:
            loss = loss + aux
        y = batch[1][:, 0, ...]

        return y, preds, loss

    def training_step(
        self, batch: tuple[Tensor, Tensor], batch_idx: int
    ) -> Tensor:
        """Training step.

        Runs a standard single-pass update, or a SAM two-pass update when
        ``cfg.optimizer.name == "SAM"`` (``automatic_optimization`` is False).

        Args:
            batch: Tuple of (inputs, targets).
            batch_idx: Index of the batch.

        Returns:
            Loss value from the first (unperturbed) forward pass.
        """
        if self._use_sam:
            return self._sam_training_step(batch)

        y, preds, loss = self._common_step(batch)

        # Log metrics (compute and log happens in on_train_epoch_end)
        self.train_loss.update(loss)
        self.train_accuracy.update(preds, y)
        self.train_f1.update(preds, y)
        self.train_iou.update(preds, y)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True)

        return loss

    def _sam_training_step(self, batch: tuple[Tensor, Tensor]) -> Tensor:
        """SAM two-step manual training update.

        Pass 1 — gradient at current weights ``w``:
            compute loss → backprop → clip → first_step (perturb weights)
        Pass 2 — gradient at perturbed weights ``w + e(w)``:
            compute loss → backprop → clip → second_step (restore + update)

        Metrics are logged from pass 1 (predictions on unperturbed weights).

        Args:
            batch: Tuple of (inputs, targets).

        Returns:
            Loss from pass 1.
        """
        opt = self.optimizers()
        assert isinstance(opt, SAM), (
            "SAM training step requires a SAM optimizer"
        )

        # --- Pass 1: gradient at w ---
        y, preds, loss = self._common_step(batch)
        self.manual_backward(loss)
        self.clip_gradients(  # type: ignore[arg-type]
            opt, gradient_clip_val=1.0, gradient_clip_algorithm="norm"
        )
        opt.first_step(zero_grad=True)

        # --- Pass 2: gradient at w + e(w) ---
        _, _, loss2 = self._common_step(batch)
        self.manual_backward(loss2)
        self.clip_gradients(  # type: ignore[arg-type]
            opt, gradient_clip_val=1.0, gradient_clip_algorithm="norm"
        )
        opt.second_step(zero_grad=True)

        # Metrics from pass 1 (unperturbed weights are the "real" model state)
        self.train_loss.update(loss)
        self.train_accuracy.update(preds, y)
        self.train_f1.update(preds, y)
        self.train_iou.update(preds, y)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True)

        return loss

    def validation_step(
        self, batch: tuple[Tensor, Tensor], batch_idx: int
    ) -> Tensor:
        """Validation step.

        Args:
            batch: Tuple of (inputs, targets).
            batch_idx: Index of the batch.

        Returns:
            Dictionary containing predictions, targets, and inputs for callbacks.
        """
        y, preds, loss = self._common_step(batch)
        # Update metrics (compute and log happens in on_validation_epoch_end)
        self.val_loss.update(loss)
        self.val_accuracy.update(preds, y)
        self.val_f1.update(preds, y)
        self.val_iou.update(preds, y)
        self.val_per_class_f1.update(preds, y)

        return loss

    def _get_base_lr(self) -> float:
        """Extract base LR from optimizer config (handles both SAM and standard)."""
        p = self.cfg.optimizer.parameters
        if self.cfg.optimizer.name == "SAM":
            return float(p.base_optimizer_params.lr)
        return float(p.lr)

    def configure_optimizers(self) -> dict:  # type: ignore[override]
        """Configure optimizer and learning rate scheduler.

        When the underlying model exposes ``get_parameter_groups``, parameter
        groups with layer-wise LR decay (LLRD) are passed to the optimizer
        instead of a flat ``self.parameters()`` call.

        When using SAM, the LR scheduler is attached to the base optimizer
        so that standard ``scheduler.step()`` calls update learning rates
        correctly (SAM shares ``param_groups`` with its base optimizer).

        Returns:
            Dictionary with optimizer and optionally scheduler.
        """
        if hasattr(self.model, "get_parameter_groups"):
            params = self.model.get_parameter_groups(  # type: ignore[operator]
                base_lr=self._get_base_lr()
            )
        else:
            params = list(self.parameters())
        optimizer = get_optimizer(self.cfg.optimizer)(params)  # type: ignore[operator]
        sched_target = (
            optimizer.base_optimizer
            if isinstance(optimizer, SAM)
            else optimizer
        )
        scheduler = get_lr_scheduler(self.cfg.scheduler)(sched_target)  # type: ignore[operator]
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }

    def on_train_epoch_end(self) -> None:
        """Called at the end of training epoch."""
        # Compute and log metrics (not passing metric objects directly to avoid warnings)
        self.log(
            "train/loss",
            self.train_loss.compute(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "train/accuracy",
            self.train_accuracy.compute(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "train/f1",
            self.train_f1.compute(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "train/iou",
            self.train_iou.compute(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.train_accuracy.reset()
        self.train_f1.reset()
        self.train_iou.reset()
        self.train_loss.reset()

    def on_train_end(self) -> None:
        """Log hyperparameters and best validation IoU to the HParams tab."""
        if self.logger:
            self.logger.log_hyperparams(
                self.hparams,  # type: ignore[arg-type]
                {"hp_metric": self._best_val_iou},
            )

    def on_validation_epoch_end(self) -> None:
        """Called at the end of validation epoch."""
        # Compute and log metrics (not passing metric objects directly to avoid warnings)
        self.log(
            "val/loss",
            self.val_loss.compute(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "val/accuracy",
            self.val_accuracy.compute(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "val/f1",
            self.val_f1.compute(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        val_iou = self.val_iou.compute()
        self._best_val_iou = max(self._best_val_iou, val_iou.item())
        self.log(
            "val/iou",
            val_iou,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        per_class_f1 = self.val_per_class_f1.compute()
        for c, dice in enumerate(per_class_f1):
            self.log(
                f"val/dice_class_{c}",
                dice,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
            )

        self.val_loss.reset()
        self.val_accuracy.reset()
        self.val_f1.reset()
        self.val_iou.reset()
        self.val_per_class_f1.reset()

    def predict_step(
        self, batch: tuple[Tensor, Tensor], batch_idx: int
    ) -> dict:
        """Predict step for inference.

        Args:
            batch: Tuple of (inputs, targets).
            batch_idx: Index of the batch.

        Returns:
            Dictionary containing predictions, targets, inputs, and logits.
            ``x`` is included so the post-processing pipeline can save
            side-by-side comparison images without a separate dataloader pass.
        """
        logits = self(batch[0])
        preds = logits.argmax(dim=1)
        y = batch[1][:, 0, ...]

        return {"preds": preds, "y": y, "logits": logits, "x": batch[0]}
