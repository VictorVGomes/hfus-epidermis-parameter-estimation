"""Skin-layer biomarker estimation from segmentation masks.

Runs one regression experiment per biomarker defined in the selected
dataset config (``conf/measure/dataset/<name>.yaml``).  For the default
``ultrassompele`` dataset that is:

  - **thickness**: morphological (column-height) statistics of the
    epidermis mask predict the reference epidermis thickness (μm).
  - **echogenicity**: pixel-intensity / texture statistics of the raw
    ultrasound image gated by the epidermis mask predict the reference
    echogenicity (a.u.).

Nothing about a dataset is hardcoded here — image/mask/ground-truth
paths, id parsing, class-index layout and the experiment list all come
from the Hydra config, so the same code runs on any dataset.

Usage:
    uv run src/regression/measure.py \\
        measure/dataset.predictions_dir=outputs/<run>/predictions/postprocessed
    uv run src/regression/measure.py measure/dataset=<name> task=thickness

Author:
    Victor Vinicius Gomes (UNICAMP)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import cv2
import hydra
from loguru import logger
import numpy as np
from omegaconf import DictConfig, OmegaConf
import pandas as pd
from scipy.stats import entropy as _entropy
from scipy.stats import kurtosis as _kurtosis
from scipy.stats import skew as _skew

from src.regression.regression_utils import (
    make_id_extractor,
    plot_bland_altman,
    plot_error_distribution,
    plot_feature_correlation,
    plot_feature_selection,
    plot_metrics_comparison,
    plot_predicted_vs_actual,
    plot_prediction_distribution,
    plot_residuals,
    run_regression,
    save_results_table,
    select_features,
)

# Feature key order for the zero-mask fallback in the intensity feature set.
_ECHO_FEAT_KEYS: tuple[str, ...] = (
    "mean_intensity",
    "median_intensity",
    "std_intensity",
    "p10_intensity",
    "p25_intensity",
    "p75_intensity",
    "p90_intensity",
    "iqr_intensity",
    "max_intensity",
    "min_intensity",
    "coeff_var",
    "skewness",
    "kurtosis",
    "entropy",
    "energy",
    "contrast_vs_sleb",
    "contrast_vs_bg",
    "relative_to_image",
    "grad_mean",
    "grad_std",
)


# ── Image loading ─────────────────────────────────────────────────────


def _load_gray(path: Path, target_hw: tuple[int, int]) -> np.ndarray:
    """Load a TIFF as uint8 grayscale resized to *target_hw* (H, W)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = target_hw
    return cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)


# ── Feature extractors ────────────────────────────────────────────────


def morphological_features(
    mask: np.ndarray, class_id: int, prefix: str
) -> dict[str, float]:
    """Per-column / per-row morphological statistics for one class layer.

    All values are in pixel units at the fixed model input resolution.

    Args:
        mask: ``(H, W)`` uint8 class-index segmentation mask.
        class_id: Integer class label to extract.
        prefix: String prefix for all returned feature keys.

    Returns:
        Dict of 16 scalar features keyed as ``"{prefix}_{name}"``.
    """
    layer = (mask == class_id).astype(np.float32)
    col_heights = layer.sum(axis=0)
    row_widths = layer.sum(axis=1)
    nz_cols = col_heights[col_heights > 0]
    nz_rows = row_widths[row_widths > 0]
    _, w = mask.shape

    def _pct(arr: np.ndarray, q: float) -> float:
        return float(np.percentile(arr, q)) if len(arr) > 0 else 0.0

    mean_col = float(nz_cols.mean()) if len(nz_cols) > 0 else 0.0
    std_col = float(nz_cols.std()) if len(nz_cols) > 0 else 0.0
    p25, p75 = _pct(nz_cols, 25), _pct(nz_cols, 75)

    rows_with = np.where(row_widths > 0)[0]
    row_span = (
        int(rows_with[-1] - rows_with[0] + 1) if len(rows_with) > 0 else 0
    )

    return {
        f"{prefix}_total_area": float(layer.sum()),
        f"{prefix}_mean_col_height": mean_col,
        f"{prefix}_median_col_height": _pct(nz_cols, 50),
        f"{prefix}_std_col_height": std_col,
        f"{prefix}_p10_col_height": _pct(nz_cols, 10),
        f"{prefix}_p25_col_height": p25,
        f"{prefix}_p75_col_height": p75,
        f"{prefix}_p90_col_height": _pct(nz_cols, 90),
        f"{prefix}_max_col_height": (
            float(nz_cols.max()) if len(nz_cols) > 0 else 0.0
        ),
        f"{prefix}_iqr_col_height": p75 - p25,
        f"{prefix}_coeff_var_col": std_col / (mean_col + 1e-6),
        f"{prefix}_skewness_col": (
            float(_skew(nz_cols)) if len(nz_cols) > 1 else 0.0
        ),
        f"{prefix}_kurtosis_col": (
            float(_kurtosis(nz_cols)) if len(nz_cols) > 1 else 0.0
        ),
        f"{prefix}_coverage": float(len(nz_cols)) / w,
        f"{prefix}_row_span": float(row_span),
        f"{prefix}_mean_row_width": (
            float(nz_rows.mean()) if len(nz_rows) > 0 else 0.0
        ),
    }


def intensity_features(
    gray: np.ndarray,
    mask: np.ndarray,
    layer_id: int,
    sleb_id: int | None,
    bg_id: int | None,
) -> dict[str, float]:
    """Intensity and texture features of the *layer_id* region.

    Pixel statistics are computed inside the target layer mask.  Contrast
    ratios compare that layer against adjacent tissue classes (SLEB,
    background) to capture the relative brightness underpinning the manual
    echogenicity score.  Gradient-magnitude features capture speckle
    texture.  Class ids are supplied from the dataset config, so the same
    routine works for any class layout; ``None`` disables a contrast term.

    Args:
        gray: ``(H, W)`` uint8 grayscale image at mask resolution.
        mask: ``(H, W)`` uint8 class-index segmentation mask.
        layer_id: Class id of the layer to characterise.
        sleb_id: Class id used for the ``contrast_vs_sleb`` term (or None).
        bg_id: Class id used for the ``contrast_vs_bg`` term (or None).

    Returns:
        Dict of 20 scalar feature values.
    """
    epi_pixels = gray[mask == layer_id].astype(np.float32)
    img_mean = float(gray.astype(np.float32).mean())

    def _smean(class_id: int | None) -> float:
        if class_id is None:
            return 0.0
        arr = gray[mask == class_id].astype(np.float32)
        return float(arr.mean()) if len(arr) > 0 else 0.0

    eps = 1e-6
    epi_mean = float(epi_pixels.mean()) if len(epi_pixels) > 0 else 0.0
    sleb_mean = _smean(sleb_id)
    bg_mean = _smean(bg_id)

    if len(epi_pixels) == 0:
        return {k: 0.0 for k in _ECHO_FEAT_KEYS}

    p10 = float(np.percentile(epi_pixels, 10))
    p25 = float(np.percentile(epi_pixels, 25))
    p75 = float(np.percentile(epi_pixels, 75))
    p90 = float(np.percentile(epi_pixels, 90))

    # Shannon entropy from intensity histogram (texture complexity)
    hist, _ = np.histogram(epi_pixels, bins=32, range=(0.0, 256.0))
    norm_hist = (hist + 1e-10) / (hist.sum() + 32 * 1e-10)
    ent = float(_entropy(norm_hist))

    # Energy (uniformity of the distribution)
    energy = float(np.sum((epi_pixels / 255.0) ** 2) / len(epi_pixels))

    # Sobel gradient magnitude within the layer (speckle texture)
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    epi_grad = np.sqrt(sx**2 + sy**2)[mask == layer_id]

    return {
        "mean_intensity": epi_mean,
        "median_intensity": float(np.median(epi_pixels)),
        "std_intensity": float(epi_pixels.std()),
        "p10_intensity": p10,
        "p25_intensity": p25,
        "p75_intensity": p75,
        "p90_intensity": p90,
        "iqr_intensity": p75 - p25,
        "max_intensity": float(epi_pixels.max()),
        "min_intensity": float(epi_pixels.min()),
        "coeff_var": float(epi_pixels.std()) / (epi_mean + eps),
        "skewness": float(_skew(epi_pixels)),
        "kurtosis": float(_kurtosis(epi_pixels)),
        "entropy": ent,
        "energy": energy,
        "contrast_vs_sleb": epi_mean / (sleb_mean + eps),
        "contrast_vs_bg": epi_mean / (bg_mean + eps),
        "relative_to_image": epi_mean / (img_mean + eps),
        "grad_mean": (float(epi_grad.mean()) if len(epi_grad) > 0 else 0.0),
        "grad_std": (float(epi_grad.std()) if len(epi_grad) > 0 else 0.0),
    }


# ── Shared regression + plotting pipeline ────────────────────────────


def _experiment(
    records: list[dict],
    gt_series: pd.Series,
    experiment_key: str,
    display_name: str,
    unit: str,
    train_ids: set[str],
    test_ids: set[str],
    out_dir: Path,
) -> None:
    """Run the full regression pipeline for one measurement target.

    Args:
        records: Feature dicts (each with a ``patient_id`` key).
        gt_series: Ground-truth target values indexed by ``patient_id``.
        experiment_key: Column name used for the joined target.
        display_name: Human-readable name for plot titles.
        unit: Physical unit string for axis labels.
        train_ids: Patient ids in the training split.
        test_ids: Patient ids in the test split.
        out_dir: Root output directory for this experiment.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    feat_df = pd.DataFrame(records).set_index("patient_id").sort_index()
    feature_cols = list(feat_df.columns)
    logger.info(
        f"[{experiment_key}] {len(feature_cols)} features, "
        f"{len(feat_df)} patients."
    )

    target = gt_series.rename(experiment_key)
    df = feat_df.join(target, how="inner")
    logger.info(
        f"[{experiment_key}] Matched {len(df)} "
        f"(dropped {len(feat_df) - len(df)} unmatched)."
    )
    df.to_csv(out_dir / "features.csv")

    train_df = df[df.index.isin(train_ids)]
    test_df = df[df.index.isin(test_ids)]
    logger.info(
        f"[{experiment_key}] train={len(train_df)}, test={len(test_df)}"
    )

    y_train = train_df[experiment_key].values.astype(float)
    y_test = test_df[experiment_key].values.astype(float)

    # Feature selection (training data only — no leakage)
    X_train_all = train_df[feature_cols].values
    selected_cols, sel_stats = select_features(
        X_train_all, y_train, feature_cols
    )
    plot_feature_selection(sel_stats, plots_dir, target_col=experiment_key)

    X_train = train_df[selected_cols].values
    X_test = test_df[selected_cols].values

    results = run_regression(X_train, y_train, X_test, y_test)
    save_results_table(results, out_dir)

    lbl = f"{display_name} ({unit})"
    plot_predicted_vs_actual(
        results,
        plots_dir,
        xlabel=f"True {lbl}",
        ylabel=f"Predicted {lbl}",
        title=f"{display_name} — predicted vs actual (test set)",
    )
    plot_residuals(results, plots_dir, xlabel=f"True {lbl}")
    plot_bland_altman(results, plots_dir, unit=unit)
    plot_error_distribution(
        results, plots_dir, ylabel=f"Absolute error ({unit})"
    )
    plot_metrics_comparison(results, plots_dir, unit=unit)
    plot_prediction_distribution(results, plots_dir, xlabel=lbl)
    plot_feature_correlation(
        train_df, selected_cols, experiment_key, plots_dir
    )
    logger.success(f"[{experiment_key}] Done. Outputs → {out_dir}")


# ── Reusable dataset helpers (shared with src/regression/fit_regressors.py) ──────


def resolve_experiments(ds: DictConfig, task: str) -> tuple[dict, list[str]]:
    """Return the full experiment dict and the selected subset for *task*."""
    experiments = cast(
        dict[str, Any], OmegaConf.to_container(ds.experiments, resolve=True)
    )
    if task != "all" and task not in experiments:
        raise SystemExit(
            f"task='{task}' is not a configured experiment. "
            f"Choose 'all' or one of {sorted(experiments)}."
        )
    selected = list(experiments) if task == "all" else [task]
    return experiments, selected


def extract_feature_records(
    ds: DictConfig, selected: list[str]
) -> dict[str, list[dict]]:
    """Extract per-image feature dicts for each selected experiment.

    Loads the ``.npy`` masks in ``ds.predictions_dir`` (and the raw images
    when an experiment needs intensity features), applies the configured
    feature extractor, and tags each record with its ``patient_id``.
    """
    experiments = OmegaConf.to_container(ds.experiments, resolve=True)
    classes = OmegaConf.to_container(ds.classes, resolve=True)
    assert isinstance(experiments, dict) and isinstance(classes, dict)
    id_of = make_id_extractor(ds.id_pattern)

    images_dir = Path(ds.images.dir)
    predictions_dir = Path(ds.predictions_dir)

    need_images = any(
        experiments[k]["feature_set"] == "intensity" for k in selected
    )
    tif_files: dict[str, Path] = {}
    if need_images:
        tif_files = {
            id_of(p.stem): p for p in sorted(images_dir.glob(ds.images.glob))
        }
        logger.info(f"Found {len(tif_files)} images in {images_dir}")

    logger.info(f"Loading masks from {predictions_dir}")
    mask_files = sorted(predictions_dir.glob("*.npy"))
    if not mask_files:
        raise SystemExit(f"No .npy masks found in {predictions_dir}")

    records: dict[str, list[dict]] = {k: [] for k in selected}
    skipped: dict[str, list[str]] = {k: [] for k in selected}

    for mpath in mask_files:
        pid = id_of(mpath.stem)
        mask = np.load(mpath)
        gray: np.ndarray | None = None
        for key in selected:
            exp = experiments[key]
            layer_id = int(classes[exp["layer"]])
            if exp["feature_set"] == "morphological":
                feats = morphological_features(mask, layer_id, exp["layer"])
            else:
                if pid not in tif_files:
                    skipped[key].append(pid)
                    continue
                if gray is None:
                    gray = _load_gray(tif_files[pid], target_hw=mask.shape)
                feats = intensity_features(
                    gray,
                    mask,
                    layer_id,
                    classes.get("sleb"),
                    classes.get("background"),
                )
            record: dict[str, float | str] = {**feats, "patient_id": pid}
            records[key].append(record)

    for key, missing in skipped.items():
        if missing:
            logger.warning(
                f"[{key}] Skipped {len(missing)} samples with no image: "
                f"{missing[:5]}{'...' if len(missing) > 5 else ''}"
            )
    return records


def load_ground_truth(ds: DictConfig) -> pd.DataFrame:
    """Load the ground-truth table indexed by ``patient_id``."""
    gt_raw = pd.read_excel(ds.ground_truth.path)
    id_col = ds.ground_truth.id_column
    ids = gt_raw[id_col].astype(str)
    if ds.ground_truth.get("strip_id", True):
        ids = ids.str.strip()
    return (
        gt_raw.assign(**{id_col: ids})
        .rename(columns={id_col: "patient_id"})
        .set_index("patient_id")
    )


def load_split_ids(ds: DictConfig) -> tuple[set[str], set[str]]:
    """Return ``(train_ids, test_ids)`` from the split CSVs."""
    col = ds.splits.id_column
    d = Path(ds.splits.dir)
    train = set(pd.read_csv(d / ds.splits.train_file)[col].astype(str))
    test = set(pd.read_csv(d / ds.splits.test_file)[col].astype(str))
    return train, test


# ── Entry point ───────────────────────────────────────────────────────


@hydra.main(config_path="../../conf", config_name="measure", version_base=None)
def main(cfg: DictConfig) -> None:
    """Estimate the biomarkers configured for the selected dataset."""
    ds = cfg.dataset
    output_dir = Path(cfg.output_dir)

    experiments, selected = resolve_experiments(ds, cfg.task)
    records = extract_feature_records(ds, selected)
    gt_df = load_ground_truth(ds)
    train_ids, test_ids = load_split_ids(ds)

    for key in selected:
        exp = experiments[key]
        _experiment(
            records[key],
            gt_df[exp["target_column"]],
            experiment_key=key,
            display_name=exp["display_name"],
            unit=exp["unit"],
            train_ids=train_ids,
            test_ids=test_ids,
            out_dir=output_dir / key,
        )
    logger.success(f"All experiments complete → {output_dir}")


if __name__ == "__main__":
    main()
