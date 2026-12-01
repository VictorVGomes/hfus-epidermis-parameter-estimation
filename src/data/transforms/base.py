from abc import ABC, abstractmethod


class BaseTransform(ABC):
    """Base transform abstraction."""

    def __init__(self):
        """Constructor method for transform."""
        super().__init__()

    @abstractmethod
    def __call__(self, image, *args, **kwargs):
        """Application of the transform on given image."""

    @abstractmethod
    def __repr__(self):
        """Class str representation."""
