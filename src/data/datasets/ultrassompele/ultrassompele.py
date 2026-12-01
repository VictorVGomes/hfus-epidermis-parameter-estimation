"""Ultrassompele dataset (x only, no y)"""

from collections import namedtuple
from dataclasses import dataclass, field
from functools import partial
import json
from pathlib import Path
from pprint import pformat
from typing import Sequence

from loguru import logger
import mpire as mp
from omegaconf import DictConfig, OmegaConf

import src.data.augmentation as augmentation
from src.data.customtypes.data import Content, DatasetName
from src.data.datasets.base import BaseDataset
from src.data.datasets.ultrassompele.datasingleton import DataSingleton
from src.data.utils import TensorImageSaver

# Named tuple for single data point (x only)
Singleton = namedtuple("Singleton", ["x"])


@dataclass
class UltrassompeleDataset(BaseDataset):
    """Ultrassompele dataset (x values only, no y/labels).

    This dataset is used for loading ultrasound skin images without labels.
    Each image represents an ultrasound measurement.
    """

    base_path: str | Path
    cached: bool = False
    transforms: list[dict] | None = None
    augmentations: list[dict] | None = None
    normalize: bool = False
    keep_ids: set | None = None
    dataset_name: DatasetName = "ultrassompele"
    ext: str = field(default=".tif", init=False)
    x_path: Path = field(init=False)
    uids: list[str] = field(init=False)
    __n: int = field(init=False)
    singleton_files: dict[str, DataSingleton] = field(init=False)
    verbose: bool = field(default=False, init=False)

    def __post_init__(self):
        """Post initialization for Ultrassompele Dataset."""
        logger.info(f"Dataset name: {self.dataset_name}")
        base_path = Path(self.base_path)
        self.x_path = base_path / ("x" if self.cached else "")
        self.base_path = base_path
        # Get all tif files in the base directory (no subdirectory for x)
        uids = set([f.stem for f in self.x_path.glob(f"*{self.ext}")])
        self.uids = (
            sorted(
                uids.intersection(self.keep_ids),
                key=lambda s: int(s.split("_")[0].replace("P", "")),
            )
            if self.keep_ids is not None
            else sorted(
                uids, key=lambda s: int(s.split("_")[0].replace("P", ""))
            )
        )
        self.__n = len(self.uids)
        self.singleton_files = {}
        self.get_single_files()
        logger.info(
            f"Found {len(self.singleton_files)} subjects with valid observations"
        )
        if self.transforms is not None:
            logger.info(f"Logged transforms are: {pformat(self.transforms)}.")

    @property
    def n(self) -> int:
        """Return dataset size.

        Returns:
            int: Dataset size.
        """
        return self.__n

    def get_single_files(self):
        """Gather x data instances."""
        self.singleton_files = {}
        skipped = 0
        for uid in self.uids:
            x_file = self.x_path / (uid + self.ext)
            try:
                self.singleton_files[uid] = DataSingleton(
                    uid,
                    x_file,
                    self.transforms if not self.cached else None,
                )
            except Exception as e:
                logger.warning(f"Skipping {uid}: {e}")
                skipped += 1
        logger.info(f"Skipped {skipped} / {len(self.uids)} files")

    def __getitem__(self, idx: int) -> DataSingleton:
        """Get data instance based on index.

        Args:
            idx (int): Index.

        Returns:
            Singleton: Data x only (no y)
        """
        singleton = self.singleton_files[self.uids[idx]]
        if self.verbose:
            print(singleton)

        x = singleton.get().x

        if self.augmentations is not None:
            for aug_config in self.augmentations:
                aug_fn = getattr(augmentation, aug_config["name"])(
                    **aug_config.get("init_args", {})
                )
                # All augmentation functions expect (x, y). Pass a dummy y
                # and discard it — this dataset has no labels.
                x, _ = aug_fn(x, x)

        # Handle normalization - can be bool or dict with mean/std
        if self.normalize:
            if isinstance(self.normalize, dict):
                # Custom mean/std provided
                normalize_fn = augmentation.normalize(**self.normalize)
            else:
                # Use default ImageNet mean/std
                normalize_fn = augmentation.normalize()
            x = normalize_fn(x)

        return Singleton(x)

    def _img_saver(
        self, singleton: DataSingleton, imgsaver: TensorImageSaver
    ) -> None:
        """Save image.

        Args:
            singleton (DataSingleton): Data singleton object.
            imgsaver (TensorImageSaver): Image saver object.
        """
        x = singleton.get().x
        imgsaver.save(
            x,
            filename=singleton.x.stem,
            extension=self.ext,
            additional_path="x",
        )

    def make_cache(
        self, cache_path: Path, cache_info: Content, njobs: int = 1
    ) -> None:
        """Make cache of the current dataset state.

        Args:
            cache_path (Path): Path to cache.
            cache_info (Content): Cache content.
            njobs (int): Number of cores used for caching.
        """
        if self.cached:
            return
        imgsaver = TensorImageSaver(base_dir=cache_path)
        with mp.WorkerPool(njobs) as pool:
            pool.map(
                partial(self._img_saver, imgsaver=imgsaver),
                self.singleton_files.values(),
                progress_bar=True,
                iterable_len=self.n,
                progress_bar_style="rich",
                progress_bar_options={
                    "desc": f"[Caching {self.dataset_name} dataset]:",
                    "colour": "green",
                },
            )
        if isinstance(cache_info, DictConfig):
            OmegaConf.save(
                cache_info, cache_path / "cache_info.yaml", resolve=True
            )
        else:
            json.dump(
                cache_info,
                open((cache_path / "cache_info.json").as_posix(), "w"),
                indent=6,
            )
        self.base_path = cache_path
        self.cached = True
        logger.info(
            "Reinitializing dataset for cache use."
            f" Changing `base_path` parameter value to `{cache_path}`"
        )
        self.__post_init__()
        logger.success("Cache completed successfully!")

    def get_dataset_subset(self, subset: Sequence) -> BaseDataset:
        """Return a dataset subset (of uids) as a new class instance.

        Args:
            subset (Sequence): Subset of uids.

        Returns:
            BaseDataset: Dataset subset.
        """
        subset = set(self.uids) & set(subset)
        if len(subset) == 0:
            raise ValueError("Subset not found within existing uids.")
        return UltrassompeleDataset(
            base_path=self.base_path,
            cached=self.cached,
            transforms=self.transforms,
            augmentations=self.augmentations,
            normalize=self.normalize,
            keep_ids=subset,
        )
