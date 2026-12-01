"""Base dataset class"""

from abc import ABC, abstractmethod


class BaseDataset(ABC):
    """Abstract base class for all datasets."""

    @property
    @abstractmethod
    def n(self) -> int:
        """Return the number of samples in the dataset."""

    def __len__(self):
        """Return the number of samples in the dataset. Compatible with len()."""
        return self.n

    @abstractmethod
    def make_cache(self) -> None:
        """Make dataset cache."""

    def __repr__(self) -> str:
        """Data string class representation."""
        return f"""{self.__class__.__name__} with {self.n} samples."""
