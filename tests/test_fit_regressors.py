"""Unit test for src/regression/fit_regressors.py selection logic.

The full fit path runs scikit-learn ``fit`` which conflicts with a
co-loaded torch runtime on Windows (see the coverage omit for
``src/regression/fit_regressors.py``); it is exercised by running the script directly.
"""

from __future__ import annotations

from src.regression.fit_regressors import _is_better


def test_is_better_directions() -> None:
    # Higher-is-better metric.
    assert _is_better({"r2": 0.9}, {"r2": 0.5}, "r2") is True
    assert _is_better({"r2": 0.5}, {"r2": 0.9}, "r2") is False
    # Lower-is-better metric.
    assert _is_better({"mae": 1.0}, {"mae": 2.0}, "mae") is True
    assert _is_better({"mae": 3.0}, {"mae": 2.0}, "mae") is False
