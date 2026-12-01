"""Segmentation stage: train, run inference and post-process the models.

Entry points:
    - ``train.py``       — train a segmentation model (``conf/train.yaml``)
    - ``predict.py``     — inference on an unlabelled image folder
    - ``postprocess.py`` — configurable mask clean-up pipeline
Shared library:
    - ``inference.py``   — checkpoint load + folder inference + biomarker
      helpers (reused by predict, the app and fit_regressors)
"""
