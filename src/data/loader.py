"""Data Loader module"""

from pathlib import Path
from typing import Mapping

from loguru import logger
from torch import Tensor

from src.data.caching import Cache
from src.data.customtypes.data import Content, CustomName
import src.data.datasets as datasets


class DataLoader(dict):
    """Data loader"""

    def __init__(
        self,
        dsets: dict[CustomName, Content] | None,
        cache: Cache | None = None,
        cache_path: str | Path | None = None,
        njobs: int = 1,
    ) -> None:
        """Initialize the dataset loader with optional datasets and cache configuration.

        Args:
            dsets (dict[CustomName, Content] | None): A dictionary mapping custom dataset names to their content objects.
                If provided, datasets will be automatically added during initialization.
                Defaults to None.
            cache (Cache | None): A Cache object. Takes precedence over cache_path. Defaults to None.
            cache_path (str | Path | None): Path for cache. Used to build a Cache if cache is not provided.
                Defaults to None.
            njobs (int): Number of cores used for caching. Defaults to 1.

        Returns:
            None
        """
        super().__init__()
        if cache is not None:
            self.cache = cache
        elif cache_path is not None:
            self.cache = Cache(cache_path=cache_path)
        else:
            self.cache = None
        self.njobs = njobs
        logger.info(f"Number of workers set to {self.njobs}")
        if dsets and isinstance(dsets, Mapping):
            for customsetname, content in dsets.items():
                print(customsetname, content)
                self.add_dataset(customsetname, content)

    def add_dataset(self, setname: CustomName, content: Content) -> None:
        """Increment data loader with a new dataset.

        Args:
            setname (SetName): Custom dataset name.
            content (Content): Input dataset content.
        """
        dataset_name = content["dataset_name"]
        dataset_cls = getattr(datasets, dataset_name)
        if setname in self:
            logger.warning(f"Set `{setname}` already in DataLoader.")
            return

        # Fields that should not affect cache identity (runtime-only parameters)
        EXCLUDED_FROM_CACHE = {"augmentations", "normalize"}
        cache_content = content.copy()
        # Create cache content by excluding runtime-only fields
        for key in EXCLUDED_FROM_CACHE:
            if key in cache_content:
                delattr(cache_content, key)

        # Create dataset with full content (including augmentations)
        dataset = dataset_cls(**content)

        if self.cache is not None and not self.cache.invalid:
            if self.cache.contains(cache_content):
                logger.info("Retrieving cached data.")
                dataset = self.cache.get_cache(
                    content=cache_content,
                    dataset_cls=dataset_cls,
                    augmentations=content.get("augmentations"),
                    normalize=content.get("normalize"),
                )
            self.cache.add(
                dataset=dataset, content=cache_content, njobs=self.njobs
            )
        self.update({setname: dataset})

    def __repr__(self) -> str:
        """Data loader class representation.

        Returns:
            str: String class representation.
        """
        return super().__repr__()

    def __getitem__(self, dataset: CustomName) -> tuple[Tensor, Tensor]:
        """Get dataset by custom name.

        Args:
            dataset (CustomName): Custom name.

        Returns:
            tuple[Tensor, Tensor]: Dataset instance.
        """
        if dataset in self:
            return super().__getitem__(dataset)
