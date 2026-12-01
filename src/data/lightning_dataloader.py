from functools import partial

import lightning as L
from torch import Tensor
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset

from src.data.datasets.base import BaseDataset
from src.data.datasets.ultrassompele import UltrassompeleDataset
from src.data.loader import DataLoader as CustomDataLoader


class WrappedDataset(TorchDataset):  # type: ignore[type-arg]
    """PyTorch Dataset wrapper for BaseDataset instances.

    Wraps a custom BaseDataset to provide standard PyTorch Dataset interface
    for use with DataLoader.

    Attributes:
        dataset: The underlying BaseDataset instance.
    """

    def __init__(self, data: BaseDataset) -> None:
        """Initialize wrapper dataset.

        Args:
            data: BaseDataset instance to wrap.
        """
        self.dataset = data

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        """Get item from dataset.

        Args:
            idx: Index of the item.

        Returns:
            Tuple of (input, target) tensors.
        """
        x, y = self.dataset[idx]  # type: ignore[index]
        return x, y

    def __len__(self) -> int:
        """Return dataset length."""
        return self.dataset.n


class SkinDataModule(L.LightningDataModule):
    """PyTorch Lightning DataModule for skin ultrasound data.

    Provides train/val/test/predict dataloaders from a custom DataLoader
    configuration. Wraps the custom DataLoader with PyTorch Lightning
    for integration with training loops.

    Attributes:
        customloader: Custom DataLoader instance containing datasets.
        batch_size: Number of samples per batch.
        num_workers: Number of parallel data loading workers.
        loader: Partially configured DataLoader factory.
        train: Training dataset wrapper.
        valid: Validation dataset wrapper.
    """

    def __init__(
        self,
        dataloader: CustomDataLoader,
        batch_size: int = 8,
        num_workers: int = 8,
        pin_memory: bool = False,
        **_: object,
    ):
        """Initialize the DataModule.

        Args:
            dataloader: Custom DataLoader with configured datasets.
            batch_size: Batch size for training (default: 4).
            num_workers: Number of workers for data loading (default: 1).
            pin_memory: Pin CPU memory for faster host-to-device transfers.
                        Recommended when training on a dedicated GPU.
            **_: Additional keyword arguments.
        """
        super().__init__()
        self.customloader = dataloader
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.loader = partial(
            DataLoader,
            batch_size=batch_size,
            num_workers=num_workers,
            persistent_workers=True,
            pin_memory=pin_memory,
        )

    def setup(self, stage: str = "") -> None:  # type: ignore[override]
        """Setup train and validation datasets.

        Called automatically by Lightning to prepare datasets.
        """
        self.train: WrappedDataset = WrappedDataset(self.customloader["train"])  # type: ignore[arg-type]
        self.valid: WrappedDataset = WrappedDataset(self.customloader["valid"])  # type: ignore[arg-type]

    def train_dataloader(self) -> DataLoader:  # type: ignore[type-arg]
        """Create training dataloader."""
        return self.loader(self.train)

    def val_dataloader(self) -> DataLoader:  # type: ignore[type-arg]
        """Create validation dataloader."""
        return self.loader(self.valid)

    def test_dataloader(self) -> None:
        """Create test dataloader (not implemented)."""
        pass

    def predict_dataloader(self) -> DataLoader:  # type: ignore[type-arg]
        """Create prediction dataloader."""
        return self.loader(self.valid)

    def teardown(self, stage: str = "") -> None:  # type: ignore[override]
        """Cleanup after training."""
        pass


def _silence_opencv_workers(_worker_id: int) -> None:
    """Suppress OpenCV/libtiff warnings in DataLoader worker processes."""
    import cv2

    try:
        cv2.setLogLevel(0)  # type: ignore[attr-defined]
    except AttributeError:
        pass


class _UltrassompeleDataset(TorchDataset):  # type: ignore[type-arg]
    """PyTorch Dataset wrapper for UltrassompeleDataset (x + uid, no labels)."""

    def __init__(self, ds: UltrassompeleDataset) -> None:
        self.ds = ds

    def __len__(self) -> int:
        return self.ds.n

    def __getitem__(self, idx: int) -> tuple[Tensor, str]:
        singleton = self.ds[idx]
        return singleton.x, self.ds.uids[idx]  # type: ignore[return-value]


class UltrassompeleDataModule(L.LightningDataModule):
    """LightningDataModule for the unlabelled ultrassompele dataset.

    Builds an UltrassompeleDataset using the resize and normalisation
    settings extracted from a training run config, so inference always
    uses the same preprocessing as the model was trained with.

    Args:
        base_path: Path to the directory containing the .tif images.
        transforms: List of transform dicts (e.g. resize) to apply.
        augmentations: List of augmentation dicts (e.g. normalize) to apply.
        batch_size: Samples per batch.
        num_workers: DataLoader worker processes.
    """

    def __init__(
        self,
        base_path: str,
        transforms: list,  # type: ignore[type-arg]
        augmentations: list,  # type: ignore[type-arg]
        batch_size: int = 8,
        num_workers: int = 2,
    ) -> None:
        super().__init__()
        self.base_path = base_path
        self.transforms = transforms
        self.augmentations = augmentations
        self.loader = partial(
            DataLoader,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
        )

    def setup(self, stage: str = "") -> None:  # type: ignore[override]
        raw = UltrassompeleDataset(
            base_path=self.base_path,
            transforms=self.transforms,
            augmentations=self.augmentations,
        )
        self.dataset = _UltrassompeleDataset(raw)
        self.uids = raw.uids

    def predict_dataloader(self) -> DataLoader:  # type: ignore[type-arg]
        return self.loader(
            self.dataset, worker_init_fn=_silence_opencv_workers
        )
