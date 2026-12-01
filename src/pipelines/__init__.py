"""Orchestrators that chain the standalone stage apps end-to-end.

Entry points:
    - ``run_pipeline.py``            — train → predict → measure → report
    - ``run_regression_pipeline.py`` — pick a model → predict → measure
Both only wire the stages together (launched with ``uv run``); no
inference or regression logic is duplicated here.
"""
