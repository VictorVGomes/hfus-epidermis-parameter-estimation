"""Unit tests for src/models/architectures/factory.py."""

import pytest
import torch.nn as nn

from src.models.architectures.factory import Registry

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class TestRegistry:
    """Tests for the model Registry class."""

    def _fresh_registry(self) -> Registry:
        """Return a new, empty Registry for each test."""
        return Registry()

    # ------------------------------------------------------------------
    # Registration via __call__
    # ------------------------------------------------------------------

    def test_register_stores_class(self):
        reg = self._fresh_registry()

        @reg
        class MyNet(nn.Module):
            def forward(self, x):
                return x

        assert "MyNet" in reg.classes

    def test_register_returns_class_unchanged(self):
        reg = self._fresh_registry()

        @reg
        class MyNet(nn.Module):
            def forward(self, x):
                return x

        # The decorator must return the original class
        assert MyNet is reg.classes["MyNet"]

    def test_register_multiple_classes(self):
        reg = self._fresh_registry()

        @reg
        class NetA(nn.Module):
            def forward(self, x):
                return x

        @reg
        class NetB(nn.Module):
            def forward(self, x):
                return x

        assert "NetA" in reg.classes
        assert "NetB" in reg.classes

    def test_non_module_raises_assertion_error(self):
        reg = self._fresh_registry()

        with pytest.raises(AssertionError):

            @reg
            class NotAModule:
                pass

    # ------------------------------------------------------------------
    # __getitem__
    # ------------------------------------------------------------------

    def test_getitem_returns_class(self):
        reg = self._fresh_registry()

        @reg
        class MyNet(nn.Module):
            def forward(self, x):
                return x

        cls = reg["MyNet"]
        assert cls is MyNet

    def test_getitem_allows_instantiation(self):
        reg = self._fresh_registry()

        @reg
        class TinyNet(nn.Module):
            def __init__(self, n: int = 1):
                super().__init__()
                self.n = n

            def forward(self, x):
                return x

        instance = reg["TinyNet"](n=5)
        assert isinstance(instance, TinyNet)
        assert instance.n == 5

    # ------------------------------------------------------------------
    # __iter__
    # ------------------------------------------------------------------

    def test_iter_yields_class_names(self):
        reg = self._fresh_registry()

        @reg
        class Alpha(nn.Module):
            def forward(self, x):
                return x

        @reg
        class Beta(nn.Module):
            def forward(self, x):
                return x

        names = list(reg)
        assert "Alpha" in names
        assert "Beta" in names

    def test_iter_empty_registry(self):
        reg = self._fresh_registry()
        assert list(reg) == []
