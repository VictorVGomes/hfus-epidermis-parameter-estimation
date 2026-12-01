"""Reporting stage: publication figures and metric summaries.

Entry points (each a standalone Hydra app):
    - ``extract_curves.py``    — TensorBoard scalars → CSV
    - ``plot_curves.py``       — training-curve figures from the CSVs
    - ``make_diagrams.py``     — pipeline / architecture diagrams
    - ``count_params.py``      — parameter counts for a model set
    - ``summarize_metrics.py`` — best-checkpoint metric summary
"""
