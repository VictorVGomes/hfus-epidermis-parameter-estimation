"""Regression stage: masks → features → biomarker estimates.

Entry points:
    - ``measure.py``        — features + regression per dataset experiment
    - ``fit_regressors.py`` — fit and persist the best regressor per task
Shared library:
    - ``regression_utils.py`` — model registry, metrics, feature selection
      and the publication-quality plots
"""
