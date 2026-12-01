"""Ultras dataset"""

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
from src.data.datasets.ultras.datapair import DataPair, Pair
from src.data.utils import TensorImageSaver


@dataclass
class UltrasDataset(BaseDataset):
    """Ultras dataset."""

    base_path: str | Path
    cached: bool = False
    transforms: list[dict] | None = None
    augmentations: list[dict] | None = None
    normalize: bool = False
    keep_ids: set | None = None
    dataset_name: DatasetName = "ultras"
    ext: str = field(default=".png", init=False)
    x_path: Path = field(init=False)
    y_path: Path = field(init=False)
    uids: list[str] = field(init=False)
    __n: int = field(init=False)
    paired_files: dict[str, DataPair] = field(init=False)
    verbose: bool = field(default=False, init=False)

    def __post_init__(self):
        """Post initialization for Ultras Dataset."""
        logger.info(f"Dataset name: {self.dataset_name}")
        base_path = Path(self.base_path)
        self.x_path = base_path / "x"
        self.y_path = base_path / "y"
        self.base_path = base_path
        uids = set([f.stem for f in self.x_path.glob(f"*{self.ext}")])
        self.uids = (
            sorted(uids.intersection(self.keep_ids))
            if self.keep_ids is not None
            else sorted(uids)
        )
        self.__n = len(self.uids)
        self.paired_files = {}
        self.pair_files()
        logger.info(
            f"Found {len(self.paired_files)} subjects with valid observation pairs"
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

    def pair_files(self):
        """Pair up x and y data instances."""
        for uid in self.uids:
            if uid not in self.paired_files:
                self.paired_files[uid] = DataPair(
                    uid,
                    self.x_path / (uid + self.ext),
                    self.y_path / (uid + self.ext),
                    self.transforms if not self.cached else None,
                )

    def __getitem__(self, idx: int) -> Pair:
        """Get data pair instance based on index.

        Args:
            idx (int): Index.

        Returns:
            Pair: Data x, y pair
        """
        pair = self.paired_files[self.uids[idx]]
        if self.verbose:
            print(pair)

        x, y = pair.get()

        if self.augmentations is not None:
            for aug_config in self.augmentations:
                aug_fn = getattr(augmentation, aug_config["name"])(
                    **aug_config.get("init_args", {})
                )
                x, y = aug_fn(x, y)

        # Handle normalization - can be bool or dict with mean/std
        if self.normalize:
            if isinstance(self.normalize, dict):
                # Custom mean/std provided
                normalize_fn = augmentation.normalize(**self.normalize)
            else:
                # Use default ImageNet mean/std
                normalize_fn = augmentation.normalize()
            x, y = normalize_fn(x, y)

        return Pair(x, y)

    def _img_saver(self, pair: DataPair, imgsaver: TensorImageSaver) -> None:
        """Save image pair.

        Args:
            pair (DataPair): Data pair object.
            imgsaver (TensorImageSaver): Image saver object.
        """
        dpair = pair.get()
        for dname in dpair._fields:
            imgsaver.save(
                getattr(dpair, dname),
                filename=getattr(pair, dname).stem,
                extension=self.ext,
                additional_path=dname,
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
                self.paired_files.values(),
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
        return UltrasDataset(
            base_path=self.base_path,
            cached=self.cached,
            transforms=self.transforms,
            augmentations=self.augmentations,
            normalize=self.normalize,
            keep_ids=subset,
        )
