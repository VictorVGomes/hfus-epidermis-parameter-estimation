"""Caching module."""

import hashlib
import json
from pathlib import Path
from pprint import pformat
import shutil

from loguru import logger
import mpire as mp
from omegaconf import DictConfig, OmegaConf

from src.data.customtypes.data import Content
from src.data.datasets.base import BaseDataset


class Cache:
    def __init__(self, cache_path: str | Path | None) -> None:
        """Cache constructor.

        Args:
            cache_path (str | Path | None): Cache path.
                If cache_path is None, will not produce a cache.
        """
        self.invalid = cache_path is None
        if self.invalid:
            self.cache_path: Path | None = None
        else:
            self.cache_path = Path(cache_path)  # type: ignore[arg-type]
            self.cache_path.mkdir(exist_ok=True, parents=True)
            self.hashes = {p.stem for p in self.cache_path.glob("*")}
            logger.info(f"Cache initialized on `{self.cache_path.as_posix()}`")
            logger.info(f"Hashes are {pformat(self.hashes)}")

    def get_cache(
        self,
        content: Content,
        dataset_cls: type[BaseDataset],
        augmentations: list[dict] | None = None,
        normalize: bool | None = None,
    ) -> BaseDataset:
        """Retrieves a cached dataset or creates a new one from the cache directory.

        Attempts to load a dataset from the cache using a hash of the content.
        If cached data exists, updates the content's base_path to point to the cache.
        Otherwise, creates a new dataset instance marked as cached.

        Args:
            content: A Content dictionary containing dataset configuration parameters.
            dataset_cls: The BaseDataset class to instantiate for the dataset.
            augmentations: Optional list of augmentation configurations to apply at runtime.
                These are excluded from cache identity and applied after loading.
            normalize: Optional boolean to enable normalization at runtime.
                This is excluded from cache identity and applied after augmentations.

        Returns:
            A BaseDataset instance, either loaded from cache or newly created
            with cached=True flag.
        """
        if self.invalid:
            dataset_kwargs = {
                **content,
                "augmentations": augmentations,
                "normalize": normalize,
            }
            return dataset_cls(**dataset_kwargs)
        _hash = Cache.get_hash(content)
        assert self.cache_path is not None
        cached_path = self.cache_path / _hash
        content = content.copy()
        if cached_path.is_dir() and len(list(cached_path.glob("*"))) > 0:
            content["base_path"] = cached_path
        else:
            cached_path.rmdir()
        try:
            dataset_kwargs = {
                **content,
                "cached": True,
                "augmentations": augmentations,
                "normalize": normalize,
            }
            data = dataset_cls(**dataset_kwargs)
        except Exception as _:
            logger.warning("Malformed cache path. Removing problematic cache.")
            shutil.rmtree(cached_path)
        return data

    def contains(self, content: Content) -> bool:
        """Check if a content object already exists in the cache.

        Args:
            content: The Content object to check for existence in the cache.

        Returns:
            bool: True if the content exists in the cache (hash is available),
                  False otherwise.
        """
        assert self.cache_path is not None
        _hash = Cache.get_hash(content)
        return (
            _hash in self.hashes
            and len(list((self.cache_path / _hash).glob("*"))) > 0
        )

    @staticmethod
    def get_hash(content: Content) -> str:
        """
        Generate a SHA256 hash identifier for the given content.

        This static method creates a unique hash from the provided content by
        serializing it to JSON format, encoding it to UTF-8, and computing its
        SHA256 hexadecimal digest. The hash is prefixed with 'dataset-' to
        identify it as a dataset hash.

        Args:
            content (Content): The content object to be hashed. Must be JSON serializable.

        Returns:
            str: A prefixed SHA256 hash string in the format 'dataset-{hexdigest}'.

        Example:
            >>> content = {"key": "value"}
            >>> hash_id = get_hash(content)
            >>> hash_id.startswith("dataset-")
            True
        """
        if isinstance(content, DictConfig):
            content = OmegaConf.to_object(content)
        json_content = json.dumps(content).encode("utf-8")
        h = hashlib.sha256(json_content).hexdigest()
        h = "dataset-" + h
        return h

    def add(
        self, dataset: BaseDataset, content: Content, njobs: int = 1
    ) -> None:
        """Adds a dataset to the cache if it hasn't been cached already.

        Attempts to cache the dataset at the specified cache path. If the dataset
        is already cached or if the cache is invalid, the operation is skipped.

        Args:
            dataset: The dataset object to be cached.
            content: A dictionary containing cache metadata, including the dataset name
                    and other cache information.
            njobs: Number of cores used for caching data. Defaults to 1.

        Returns:
            None

        Raises:
            None
        """
        njobs = mp.cpu_count() if njobs == -1 else njobs
        if self.invalid:
            raise ValueError("No cache path passed.")
        logger.info(
            f"Attempting to cache `{content['dataset_name']}`"
            f" at `{self.cache_path}` with content {pformat(content)}"
        )
        assert self.cache_path is not None
        identifier = Cache.get_hash(content)
        if self.contains(content):
            logger.info("Dataset already in cache. Skipping cache.")
            return
        dataset.make_cache(  # type: ignore[call-arg]
            cache_path=self.cache_path / identifier,
            cache_info=content,
            njobs=min(njobs, mp.cpu_count()),
        )
        self.hashes.add(identifier)

    def undo_cache(self) -> None:
        """Removes all cached datasets from cache."""
        if self.invalid:
            logger.info("Invalid cache path. Skipping...")
            return
        else:
            if self.invalid:
                logger.info("Invalid cache path. Skipping...")
                return
            logger.info("Undoing data cache.")
            assert self.cache_path is not None
            shutil.rmtree(self.cache_path)
        logger.success("Cache successfuly removed!")

    def remove_dataset(self, content: Content) -> None:
        """Remove specific dataset from cache.

        Args:
            content (Content): Dataset content.
        """
        if self.invalid:
            logger.info("Invalid cache path. Skipping...")
            return
        assert self.cache_path is not None
        if self.contains(content):
            shutil.rmtree(self.cache_path / self.get_hash(content))
        logger.success(
            f"Dataset `{content['dataset_name']}` successfuly removed from cache!"
        )
