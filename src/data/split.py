"""Data splitter for train/validation/test set creation.

This module provides utilities for splitting datasets into
train, validation, and test sets for model training and evaluation.

Author:
    UNICAMP
"""

from collections import defaultdict
from pathlib import Path
from random import Random
from typing import Any

from loguru import logger
from omegaconf import DictConfig, OmegaConf
import typer

app = typer.Typer()


class DataSplitter:
    """Splits dataset into train/validation/test sets."""

    def __init__(self, data: list[str]) -> None:
        """Initialize the data splitter.

        Args:
            data: A sequence of unique ids.
        """
        self.data = data
        self.n = len(data)
        self.rng = Random()
        logger.info(
            f"Data splitter initialized with parameters {data[:5]}..., n={self.n}."
        )

    def make_split(
        self,
        seed: int = 42,
        train_proportion: float = 0.7,
        validation_proportion: float = 0.3,
        use_test: bool = False,
    ) -> dict[str, list[Any]]:
        """Make new data split.

        Args:
            seed: Seed for RNG-related manipulation (may be changed later on).
            train_proportion: Proportion of data for training set (0-1).
            validation_proportion: Proportion of data for validation set (0-1).
            use_test: Whether a test set will be used. If True,
                test proportion = 1 - train_proportion + validation_proportion.

        Returns:
            dict[str, list]: Mapping of split name to list of UIDs.

        Raises:
            ValueError: If proportions are invalid (not in [0, 1]) or
                if train + validation exceed 1.0.
        """
        # Validate proportions are in valid range
        if not (0.0 <= train_proportion <= 1.0):
            raise ValueError(
                f"train_proportion must be in [0, 1], got {train_proportion}"
            )
        if not (0.0 <= validation_proportion <= 1.0):
            raise ValueError(
                f"validation_proportion must be in [0, 1], got {validation_proportion}"
            )

        # Validate that proportions don't exceed available data
        total_proportion = train_proportion + validation_proportion
        if use_test:
            if total_proportion > 1.0:
                raise ValueError(
                    f"train_proportion ({train_proportion}) + validation_proportion ({validation_proportion}) "
                    f"exceeds 1.0 when use_test=True. Available for test: {1.0 - total_proportion:.2f}"
                )
        else:
            if total_proportion > 1.0:
                raise ValueError(
                    f"train_proportion ({train_proportion}) + validation_proportion ({validation_proportion}) "
                    f"exceeds 1.0. Maximum allowed: 1.0"
                )

        logger.info(
            f"Generating split with parameters: {seed=}, {train_proportion=}, {validation_proportion=}, {use_test=}."
        )
        sets: dict[str, set[Any]] = defaultdict(set)
        n = self.n
        datacopy = self.data.copy()
        self.rng.seed(seed)
        self.rng.shuffle(datacopy)
        train_obs = int(n * train_proportion)
        valid_obs = int(n * validation_proportion)
        sets["train"] = sets["train"].union(datacopy[:train_obs])
        sets["valid"] = sets["valid"].union(
            datacopy[train_obs : train_obs + valid_obs]
        )
        if use_test:
            sets["test"] = sets["test"].union(
                datacopy[train_obs + valid_obs :]
            )
        self._check_if_sets_are_disjoint(sets)
        logger.success("Splits succesfully generated!")
        result = self._make_serializable(sets)
        return OmegaConf.to_container(OmegaConf.create(result), resolve=True)  # type: ignore[return-value]

    @staticmethod
    def _check_if_sets_are_disjoint(sets: dict[str, Any]) -> None:
        """Check whether a given sets object have disjoint sets.

        Args:
            sets: Sets mapping.
        """
        assert "train" in sets and "valid" in sets, (
            "`train` and `valid` sets must be available in `sets`."
        )
        intersection: set[Any] = sets["train"] & sets["valid"]
        if "test" in sets:
            intersection = intersection & sets["test"]
        is_disjoint = len(intersection) == 0
        if not is_disjoint:
            logger.warning("Splits are not pairwise disjoint!")

    @staticmethod
    def save_split(sets: dict[str, Any], fpath: Path) -> bool:
        """Save split in given directory.

        Args:
            sets: Split to be saved.
            fpath: Directory.

        Returns:
            bool: True if saved successfully, False if file already exists.
        """
        dir: Path = fpath.parent
        if not dir.is_dir():
            dir.mkdir(parents=True, exist_ok=True)
        if fpath.is_file():
            logger.error("Cannot overwrite existing splits file.")
            return False
        serializable = DataSplitter._make_serializable(sets.copy())
        OmegaConf.save(OmegaConf.create(serializable), fpath)
        return True

    @staticmethod
    def load_split(fpath: Path) -> dict[str, Any] | None:
        """Load requested data split from given file path.

        Args:
            fpath: File path.

        Returns:
            dict[str, set]: Data split, or None if file not found.
        """
        if not fpath.is_file():
            logger.error("No such file available.")
            return None
        cfg: DictConfig = OmegaConf.load(fpath)  # type: ignore[assignment]
        sets: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
        aux = DataSplitter._convert_to_dict_set(sets)
        DataSplitter._check_if_sets_are_disjoint(aux)
        return aux

    @staticmethod
    def _make_serializable(
        sets: dict[str, Any],
    ) -> dict[str, list[Any]]:
        """Make sets object serializable.

        Args:
            sets: Original sets object (values may be sets or lists).

        Returns:
            dict[str, list]: Serializable sets object.
        """
        return {k: list(v) for k, v in sets.items()}

    @staticmethod
    def _convert_to_dict_set(sets: dict[str, Any]) -> dict[str, set[Any]]:
        """Make sets object a dict of sets.

        Args:
            sets: Dict of lists.

        Returns:
            dict[str, set]: Fixed sets object.
        """
        return {k: set(v) for k, v in sets.items()}


@app.command()
def generate_split(
    fname: str,
    train_proportion: float = 0.7,
    validation_proportion: float = 0.3,
    dataset_path: str = "data/ultras/x",
    seed: int = 42,
    save_path: str = "conf/data/splits",
) -> None:
    """Data splitter wrapper.

    Args:
        fname (str): Name given to the file to be saved.
        train_proportion (float): Train split proportion. Defaults to 0.7.
        validation_proportion (float): Validation split proportion. Defaults to 0.3.
        dataset_path (str, optional): Dataset path. Defaults to "../data/ultras/x".
        seed (int, optional): Seed for reproducible random splitting. Defaults to 42.
        save_path (str, optional): Path where split will be saved. Defaults to "conf/training/splits".
    """
    save_dir = Path(save_path)
    # Create save path if it does not exist
    save_dir.mkdir(exist_ok=True, parents=True)
    save_fpath = save_dir / (
        fname if fname.endswith(".yaml") else fname + ".yaml"
    )
    dataset_dir = Path(dataset_path)

    assert dataset_dir.is_dir(), (
        "´dataset_path´ must be an existing directory."
    )

    uids = [f.stem for f in dataset_dir.glob("*.png")]

    splitter = DataSplitter(data=uids)
    split = splitter.make_split(
        seed=seed,
        train_proportion=train_proportion,
        validation_proportion=validation_proportion,
        use_test=False,
    )

    if not save_fpath.is_file():
        splitter.save_split(split, save_fpath)


if __name__ == "__main__":
    app()
