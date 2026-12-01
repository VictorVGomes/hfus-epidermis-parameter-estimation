"""Ultras datapair: paired image class"""

from collections import namedtuple
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from torch import Tensor

import src.data.transforms as transforms

Pair = namedtuple("Pair", ["x", "y"])


class DataPair:
    """Class for defining a data pair: X, y"""

    def __init__(
        self, uid: str, x: Path, y: Path, transforms: list[dict]
    ) -> None:
        """Initializes a data pair.

        Args:
            uid (str): User/subject id.
            x (Path): Base image path.
            y (Path): Target image path.

        Raises:
            FileNotFoundError: If either x or y are not valid file paths.
        """
        self.uid = uid
        self.x = x
        self.y = y
        self.transforms = transforms
        if not x.is_file():
            raise FileNotFoundError(f"`{x}` file doesn't exist.")
        if not y.is_file():
            raise FileNotFoundError(f"`{y}` file doesn't exist.")

    def get(self) -> Pair:
        """Return the X, y image pair.

        Returns:
            Pair: X, y image pair.
        """
        x = Tensor(cv2.imread(str(self.x))).permute(2, 0, 1) / 255.0
        y = Tensor(cv2.imread(str(self.y))).permute(2, 0, 1)
        if self.transforms is not None:
            for transform in self.transforms:
                transform_fn = getattr(transforms, transform["name"])(
                    **transform["init_args"]
                )
                x = transform_fn(x, **transform["call_args"])
                y = transform_fn(y, **transform["call_args"], is_target=True)
        pair = Pair(x, y)
        return pair

    def __repr__(self):
        """Class str representation."""
        return f"""uid: {self.uid}"""

    def show(self) -> None:
        """Show image pair using matplotlib backend."""
        X, y = self.get()
        X = X.permute(1, 2, 0)
        y = y.permute(1, 2, 0).int() / 255.0
        fig, axs = plt.subplots(1, 2, figsize=(8, 5))
        axs = axs.flatten()
        fig.suptitle(f"X, y pair for uid: {self.uid}")
        axs[0].imshow(X)
        axs[0].set_title("Original image")
        axs[1].imshow(y)
        axs[1].set_title("Target image")
        plt.show()
