"""Ultrassompele datapair: single image class (x only, no y)"""

from collections import namedtuple
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from torch import Tensor

import src.data.transforms as transforms

# Single data point (x only, no y)
Singleton = namedtuple("Singleton", ["x"])


class DataSingleton:
    """Class for defining a data pair: X only (no y/labels)"""

    def __init__(
        self, uid: str, x: Path, transforms: list[dict] | None = None
    ) -> None:
        """Initializes a data Singleton (x only).

        Args:
            uid (str): User/subject id.
            x (Path): Base image path.
            transforms (list[dict]): List of transforms to apply.

        Raises:
            FileNotFoundError: If x is not a valid file path.
        """
        self.uid = uid
        self.x = x
        self.transforms = transforms
        if not x.is_file():
            raise FileNotFoundError(f"`{x}` file doesn't exist.")

    def get(self) -> Singleton:
        """Return the X image.

        Returns:
            Singleton: X image only (no y).
        """
        x = Tensor(cv2.imread(str(self.x))).permute(2, 0, 1) / 255.0
        if self.transforms is not None:
            for transform in self.transforms:
                transform_fn = getattr(transforms, transform["name"])(
                    **transform["init_args"]
                )
                x = transform_fn(x, **transform["call_args"])
        singleton = Singleton(x)
        return singleton

    def __repr__(self):
        """Class str representation."""
        return f"""uid: {self.uid}"""

    def show(self) -> None:
        """Show image using matplotlib backend."""
        X = self.get().x
        X = X.permute(1, 2, 0)
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        fig.suptitle(f"X image for uid: {self.uid}")
        ax.imshow(X)
        ax.set_title("Ultrasound image")
        plt.show()
