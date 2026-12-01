"""Custom callbacks for PyTorch Lightning."""

from src.models.callbacks.jepa_ema_update import JEPAEMAUpdate
from src.models.callbacks.plateau_swa_trigger import PlateauSWATrigger

__all__ = [
    "JEPAEMAUpdate",
    "PlateauSWATrigger",
]
