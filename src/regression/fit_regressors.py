"""Fit and persist the best biomarker regressor per task.

For every experiment in the dataset config this evaluates all candidate
models (``MODELS`` in ``src/regression/regression_utils.py``) on the held-out test
split, selects the best by ``cfg.selection_metric``, and saves a
self-contained bundle::

    {selected_cols, scaler, model, model_name, metrics, feature_set,
     layer, classes, unit, ...}

The winner is chosen from data — not hardcoded — so "use only the best
model" holds per task and survives changes to the masks or dataset.  The
Streamlit app and any single-image inference load these bundles via
``src.inference.load_regressor_bundle`` / ``predict_biomarker`` and never
re-fit.  Feature extraction / selection are reused from ``src/regression/measure.py``
and ``src/regression/regression_utils.py`` — nothing is duplicated here.

Usage:
    uv run src/regression/fit_regressors.py \\
        dataset.predictions_dir=outputs/<best_run>/predictions/postprocessed
    uv run src/regression/fit_regressors.py selection_metric=mae
"""

from __future__ import annotations

from pathlib import Path

import hydra
import joblib
from loguru import logger
import numpy as np
from omegaconf import DictConfig, OmegaConf
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from src.regression.measure import (
    extract_feature_records,
    load_ground_truth,
    load_split_ids,
    resolve_experiments,
)
from src.regression.regression_utils import (
    MODELS,
    compute_regression_metrics,
    select_features,
)

# Metrics where a higher value is better (others: lower is better).
_HIGHER_BETTER = {"r2", "pearson_r"}


def _is_better(candidate: dict, incumbent: dict, metric: str) -> bool:
    if metric in _HIGHER_BETTER:
        return bool(candidate[metric] > incumbent[metric])
    return bool(candidate[metric] < incumbent[metric])


@hydra.main(
    config_path="../../conf", config_name="fit_regressors", version_base=None
)
def main(cfg: DictConfig) -> None:
    ds = cfg.dataset
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = OmegaConf.to_container(ds.classes, resolve=True)
    metric = cfg.selection_metric
    candidates = (
        list(cfg.candidates) if cfg.candidates is not None else list(MODELS)
    )
    logger.info(f"Selecting best of {candidates} by '{metric}' (test split).")

    experiments, selected = resolve_experiments(ds, cfg.task)
    records = extract_feature_records(ds, selected)
    gt_df = load_ground_truth(ds)
    train_ids, test_ids = load_split_ids(ds)

    for key in selected:
        exp = experiments[key]
        feat_df = (
            pd.DataFrame(records[key]).set_index("patient_id").sort_index()
        )
        feature_cols = list(feat_df.columns)
        target = gt_df[exp["target_column"]].rename(key)
        df = feat_df.join(target, how="inner")
        train_df = df[df.index.isin(train_ids)]
        test_df = df[df.index.isin(test_ids)]

        y_train = train_df[key].values.astype(float)
        y_test = test_df[key].values.astype(float)

        selected_cols, _ = select_features(
            train_df[feature_cols].values, y_train, feature_cols
        )
        scaler = StandardScaler().fit(train_df[selected_cols].values)
        x_train = scaler.transform(train_df[selected_cols].values)
        x_test = scaler.transform(test_df[selected_cols].values)

        # ── Evaluate every candidate on the test split ────────────────
        fitted: dict[str, tuple] = {}
        for name in candidates:
            model = clone(MODELS[name])
            model.fit(x_train, y_train)
            y_pred = np.asarray(model.predict(x_test)).ravel()
            fitted[name] = (model, compute_regression_metrics(y_test, y_pred))

        best_name = candidates[0]
        for name in candidates[1:]:
            if _is_better(fitted[name][1], fitted[best_name][1], metric):
                best_name = name
        best_model, best_metrics = fitted[best_name]

        logger.info(
            f"[{key}] model comparison on {len(test_df)} test samples:"
        )
        for name, (_, m) in fitted.items():
            mark = "  <-- best" if name == best_name else ""
            logger.info(
                f"  {name:12s} R2={m['r2']:.3f}  MAE={m['mae']:.2f}  "
                f"RMSE={m['rmse']:.2f}  r={m['pearson_r']:.3f}{mark}"
            )

        bundle = {
            "experiment": key,
            "display_name": exp["display_name"],
            "unit": exp["unit"],
            "feature_set": exp["feature_set"],
            "layer": exp["layer"],
            "classes": classes,
            "selected_cols": selected_cols,
            "scaler": scaler,
            "model": best_model,
            "model_name": best_name,
            "selection_metric": metric,
            "metrics": best_metrics,
            "n_train": int(len(train_df)),
        }
        path = out_dir / f"{key}.joblib"
        joblib.dump(bundle, path)
        logger.success(
            f"[{key}] best={best_name} "
            f"({metric}={best_metrics[metric]:.3f}) "
            f"on {len(selected_cols)} features → {path}"
        )


if __name__ == "__main__":
    main()
