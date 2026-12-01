"""Shared utilities for skin layer regression experiments.

Provides the model registry (Linear, PCR, Quantile), metrics computation,
consolidated results table saving, feature selection, and
publication-quality plotting functions — all consumed by ``src/regression/measure.py``.

Author:
    Victor Vinicius Gomes (UNICAMP)
"""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
from loguru import logger
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import (
    LinearRegression,
    QuantileRegressor,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline

# ── Publication-quality style ─────────────────────────────────────────

_PUB_RC: dict[str, object] = {
    # Serif body (Times New Roman) + STIX math, to match the dissertation
    # text and the EDA figures. On a host without Times New Roman these fall
    # back to another serif; regenerate on Windows for true Times.
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.framealpha": 0.88,
    "legend.edgecolor": "#cccccc",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": ":",
    "grid.color": "#aaaaaa",
    "lines.linewidth": 1.5,
    "figure.autolayout": False,
}

# Wong (2011) colorblind-friendly palette
_PALETTE: list[str] = [
    "#0072B2",  # blue
    "#E69F00",  # amber
    "#009E73",  # teal
    "#D55E00",  # vermillion
    "#CC79A7",  # pink
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
]

matplotlib.rcParams.update(_PUB_RC)

# ── Model registry ────────────────────────────────────────────────────

MODEL_LABELS: dict[str, str] = {
    "linear": "Linear",
    "pcr": "PCR",
    "quantile_50": "Quantile (q=0.5)",
}

MODELS: dict[str, object] = {
    "linear": LinearRegression(),
    "pcr": Pipeline(
        [
            ("pca", PCA(n_components=0.95, svd_solver="full")),
            ("lr", LinearRegression()),
        ]
    ),
    "quantile_50": QuantileRegressor(quantile=0.5, alpha=0.0),
}


# ── Helpers ───────────────────────────────────────────────────────────


def make_id_extractor(pattern: str) -> Callable[[str], str]:
    """Build a patient-id extractor from a regex *pattern*.

    Group 1 of the match is returned as the id; if the pattern has no
    capturing group the whole match is used.  Falls back to the raw stem
    when nothing matches.

    Example: pattern ``r'^([^_]+)'`` maps ``'P01_29_ANOS'`` → ``'P01'``.

    Args:
        pattern: Regular expression applied to each filename stem.

    Returns:
        A function ``stem -> id``.
    """
    compiled = re.compile(pattern)

    def _extract(stem: str) -> str:
        m = compiled.search(stem)
        if m is None:
            return stem
        return m.group(1) if m.groups() else m.group(0)

    return _extract


def _stars(p: float) -> str:
    """Return APA-style significance stars for a p-value."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


# ── Metrics ───────────────────────────────────────────────────────────


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, R², and Pearson r.

    Args:
        y_true: Ground-truth target values.
        y_pred: Predicted target values.

    Returns:
        Dict with ``mae``, ``rmse``, ``r2``, ``pearson_r``,
        ``pearson_p``.
    """
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    pearson_r, pearson_p = stats.pearsonr(y_true, y_pred)
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
    }


# ── Results table ─────────────────────────────────────────────────────


def save_results_table(
    results: dict[str, dict],
    output_dir: Path,
    filename: str = "metrics",
) -> pd.DataFrame:
    """Save a consolidated metrics table and pretty-log it.

    Writes ``<filename>.csv`` and ``<filename>.json``.

    Args:
        results: ``{name: {y_true, y_pred, metrics, model}}``.
        output_dir: Directory to save the files.
        filename: Base name (without extension).

    Returns:
        The metrics DataFrame.
    """
    rows = [{"model": name, **res["metrics"]} for name, res in results.items()]
    df = pd.DataFrame(rows).set_index("model")
    df.to_csv(output_dir / f"{filename}.csv")
    with open(output_dir / f"{filename}.json", "w") as f:
        json.dump(rows, f, indent=2)

    header = (
        f"{'Model':<20} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'Pearson r':>10}"
    )
    sep = "-" * len(header)
    logger.info(sep)
    logger.info(header)
    logger.info(sep)
    for name, res in results.items():
        m = res["metrics"]
        logger.info(
            f"{name:<20} {m['mae']:>8.2f} {m['rmse']:>8.2f} "
            f"{m['r2']:>8.4f} {m['pearson_r']:>10.4f}"
        )
    logger.info(sep)
    logger.info(f"Saved {filename}.csv / .json → {output_dir}")
    return df


# ── Plot internals ────────────────────────────────────────────────────


def _shared_lim(
    results: dict[str, dict],
    pad: float = 5.0,
) -> tuple[float, float]:
    all_true = np.concatenate([v["y_true"] for v in results.values()])
    all_pred = np.concatenate([v["y_pred"] for v in results.values()])
    lo = min(float(all_true.min()), float(all_pred.min())) - pad
    hi = max(float(all_true.max()), float(all_pred.max())) + pad
    return lo, hi


def _subplot_grid(n: int, max_cols: int = 4) -> tuple[int, int]:
    ncols = min(n, max_cols)
    nrows = (n + ncols - 1) // ncols
    return nrows, ncols


def _grid_axes(
    n: int, cell_w: float, cell_h: float
) -> tuple[plt.Figure, np.ndarray]:
    """Create a per-model subplot grid and return the flattened axes."""
    nrows, ncols = _subplot_grid(n)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(cell_w * ncols, cell_h * nrows),
        squeeze=False,
    )
    return fig, axes.flatten()


def _hide_extra_axes(axes: np.ndarray, n: int) -> None:
    """Hide the trailing axes left empty by an incomplete grid."""
    for ax in axes[n:]:
        ax.set_visible(False)


def _save_fig(fig: plt.Figure, out: Path) -> None:
    """Save 300 DPI PNG and vector PDF."""
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out.name} → {out.parent}")


def _label(name: str) -> str:
    """Return the display label for a model key."""
    return MODEL_LABELS.get(name, name)


def _annotation_box(
    ax: plt.Axes,
    text: str,
    x: float,
    y: float,
    ha: str = "left",
    va: str = "top",
) -> None:
    """Place a rounded, semi-transparent white annotation box in *ax*."""
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=7.5,
        va=va,
        ha=ha,
        linespacing=1.5,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="#cccccc",
            alpha=0.92,
        ),
    )


def _metrics_box(
    ax: plt.Axes,
    m: dict[str, float],
    x: float = 0.04,
    y: float = 0.96,
    ha: str = "left",
    va: str = "top",
) -> None:
    """Place a rounded metrics annotation box inside *ax*."""
    p_str = "p<0.001" if m["pearson_p"] < 0.001 else f"p={m['pearson_p']:.3f}"
    txt = (
        f"$R^2$={m['r2']:.3f}   MAE={m['mae']:.1f}\n"
        f"RMSE={m['rmse']:.1f}   $r$={m['pearson_r']:.3f} "
        f"({p_str})"
    )
    _annotation_box(ax, txt, x, y, ha=ha, va=va)


def _corr_bars(
    ax: plt.Axes,
    r_values: np.ndarray,
    labels: list[str],
    bar_colors: list[str],
    text_colors: list[str],
    xpad: float = 1.25,
) -> None:
    """Horizontal Pearson-r bar chart with tip labels and ±0.3 refs.

    Shared body of :func:`plot_feature_correlation` and
    :func:`plot_feature_selection`; the caller supplies per-bar colours,
    labels and the title/legend.
    """
    n = len(r_values)
    ax.barh(
        range(n),
        r_values,
        color=bar_colors,
        alpha=0.85,
        edgecolor="white",
    )
    abs_max = float(np.abs(r_values).max()) if n else 1.0
    for i, (r, tc) in enumerate(zip(r_values, text_colors, strict=True)):
        offset = 0.025 * abs_max * (1 if r >= 0 else -1)
        ax.text(
            r + offset,
            i,
            f"{r:+.2f}",
            va="center",
            ha="left" if r >= 0 else "right",
            fontsize=7.5,
            color=tc,
        )
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(0, color="#555555", lw=0.9)
    ax.axvline(0.3, color="#888888", lw=0.9, linestyle=":", label="r = ±0.3")
    ax.axvline(-0.3, color="#888888", lw=0.9, linestyle=":")
    ax.set_xlim(-abs_max * xpad, abs_max * xpad)


# ── Public plot functions ─────────────────────────────────────────────


def plot_predicted_vs_actual(
    results: dict[str, dict],
    output_dir: Path,
    ylabel: str = "Predicted",
    xlabel: str = "True",
    title: str = "Predicted vs actual (test set)",
) -> None:
    """Scatter plots of predicted vs actual values for all models.

    Each panel shows the scatter points, the perfect-prediction identity
    line, a linear trend line fitted to the predictions (to reveal
    systematic over- or under-prediction), and a metrics annotation box
    with R², MAE, RMSE, Pearson r and its p-value.

    Args:
        results: ``{name: {y_true, y_pred, metrics, model}}``.
        output_dir: Directory to save PNG and PDF.
        ylabel: Y-axis label (with units).
        xlabel: X-axis label (with units).
        title: Figure suptitle.
    """
    lo, hi = _shared_lim(results)
    n = len(results)
    fig, axes = _grid_axes(n, cell_w=3.8, cell_h=3.8)

    for ax, (name, res) in zip(axes, results.items(), strict=False):
        m = res["metrics"]
        x_band = np.array([lo, hi])

        # Identity line (perfect prediction) — black dashed, labeled so it
        # stays distinguishable from the fit line in grayscale.
        ax.plot(
            x_band,
            x_band,
            color="#000000",
            lw=1.4,
            linestyle="--",
            zorder=2,
            label="Identity (y=x)",
        )
        # Linear trend of predictions (reveals systematic bias)
        z = np.polyfit(res["y_true"], res["y_pred"], 1)
        ax.plot(
            x_band,
            np.polyval(z, x_band),
            color="#555555",
            lw=1.1,
            linestyle="-",
            zorder=3,
            label=f"Fit (slope={z[0]:.2f})",
        )
        # Data points
        ax.scatter(
            res["y_true"],
            res["y_pred"],
            s=30,
            alpha=0.75,
            color=_PALETTE[0],
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
        )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(xlabel, labelpad=3)
        ax.set_ylabel(ylabel, labelpad=3)
        ax.set_title(_label(name), fontweight="bold", pad=5)
        ax.set_aspect("equal")
        ax.legend(fontsize=7, loc="upper left", handlelength=1.2)
        _metrics_box(ax, m, x=0.97, y=0.05, ha="right", va="bottom")

    _hide_extra_axes(axes, n)
    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout(h_pad=2.5, w_pad=2.0)
    _save_fig(fig, output_dir / "predicted_vs_actual.png")


def plot_residuals(
    results: dict[str, dict],
    output_dir: Path,
    xlabel: str = "True value",
) -> None:
    """Residual (pred − true) vs actual for all models.

    Each panel includes the residual scatter points, the zero-bias
    reference line, and a linear trend fitted to the residuals — a
    non-zero slope indicates range-dependent bias (heteroscedastic
    under- or over-prediction).

    Args:
        results: ``{name: {y_true, y_pred, metrics, model}}``.
        output_dir: Directory to save PNG and PDF.
        xlabel: X-axis label (with units).
    """
    n = len(results)
    all_res = np.concatenate(
        [res["y_pred"] - res["y_true"] for res in results.values()]
    )
    ylim = float(np.abs(all_res).max()) * 1.25

    fig, axes = _grid_axes(n, cell_w=3.8, cell_h=3.6)

    for ax, (name, res) in zip(axes, results.items(), strict=False):
        residuals = res["y_pred"] - res["y_true"]
        x_lo, x_hi = float(res["y_true"].min()), float(res["y_true"].max())

        # Zero-bias line — black dashed, labeled for grayscale legibility.
        ax.axhline(
            0,
            color="#000000",
            lw=1.4,
            linestyle="--",
            zorder=2,
            label="Zero bias",
        )
        # Linear trend (detect range-dependent bias)
        z = np.polyfit(res["y_true"], residuals, 1)
        x_fit = np.array([x_lo, x_hi])
        ax.plot(
            x_fit,
            np.polyval(z, x_fit),
            color="#555555",
            lw=1.1,
            linestyle="-",
            zorder=3,
            label=f"Trend (slope={z[0]:.2f})",
        )
        # Points
        ax.scatter(
            res["y_true"],
            residuals,
            s=30,
            alpha=0.75,
            color=_PALETTE[1],
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
        )
        ax.set_xlabel(xlabel, labelpad=3)
        ax.set_ylabel("Residual (pred − true)", labelpad=3)
        ax.set_title(_label(name), fontweight="bold", pad=5)
        ax.set_ylim(-ylim, ylim)
        ax.legend(fontsize=7, loc="upper right", handlelength=1.2)

    _hide_extra_axes(axes, n)
    fig.suptitle(
        "Residual analysis (test set)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(h_pad=2.5, w_pad=2.0)
    _save_fig(fig, output_dir / "residuals.png")


def plot_error_distribution(
    results: dict[str, dict],
    output_dir: Path,
    ylabel: str = "Absolute error",
) -> None:
    """Violin + strip plot of absolute errors, sorted best → worst.

    Violins reveal the full error distribution shape.  Individual
    sample points are overlaid as a jittered strip.  Each violin is
    annotated with its median value.  Models are ordered left to
    right from lowest to highest median error.

    Args:
        results: ``{name: {y_true, y_pred, metrics, model}}``.
        output_dir: Directory to save PNG and PDF.
        ylabel: Y-axis label (include units).
    """
    # Sort models by median absolute error (best first)
    sorted_items = sorted(
        results.items(),
        key=lambda kv: float(
            np.median(np.abs(kv[1]["y_pred"] - kv[1]["y_true"]))
        ),
    )
    names = [kv[0] for kv in sorted_items]
    labels = [_label(n) for n in names]
    abs_errors = [
        np.abs(res["y_pred"] - res["y_true"]) for _, res in sorted_items
    ]

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.5), 5.0))

    parts = ax.violinplot(
        abs_errors,
        positions=range(len(names)),
        showmedians=True,
        showextrema=True,
    )
    for i, pc in enumerate(parts["bodies"]):
        # Gradient: best model (teal) → worst (vermillion)
        t = i / max(len(names) - 1, 1)
        r = int(0x00 + t * (0xD5 - 0x00))
        g = int(0x9E + t * (0x5E - 0x9E))
        b = int(0x73 + t * (0x00 - 0x73))
        pc.set_facecolor(f"#{r:02x}{g:02x}{b:02x}")
        pc.set_alpha(0.55)

    parts["cmedians"].set_color("#333333")
    parts["cmedians"].set_linewidth(2.0)
    for key in ("cbars", "cmins", "cmaxes"):
        parts[key].set_color("#777777")
        parts[key].set_linewidth(1.0)

    # Jittered strip
    rng = np.random.default_rng(0)
    for i, errs in enumerate(abs_errors):
        jitter = rng.uniform(-0.09, 0.09, size=len(errs))
        ax.scatter(
            i + jitter,
            errs,
            s=14,
            alpha=0.6,
            color="#333333",
            edgecolors="white",
            linewidths=0.3,
            zorder=3,
        )

    # Median value annotations
    y_max = float(max(e.max() for e in abs_errors))
    for i, errs in enumerate(abs_errors):
        med = float(np.median(errs))
        ax.text(
            i,
            med,
            f" {med:.1f}",
            va="center",
            ha="left",
            fontsize=7.5,
            fontweight="bold",
            color="#333333",
        )

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(
        "Error distribution by model — sorted best → worst (test set)",
        fontweight="bold",
    )
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, y_max * 1.18)
    fig.tight_layout()
    _save_fig(fig, output_dir / "error_distribution.png")


def plot_metrics_comparison(
    results: dict[str, dict],
    output_dir: Path,
    unit: str = "",
) -> None:
    """Four-panel horizontal bar chart comparing all metrics.

    Models are sorted by MAE (ascending) and the best model in each
    metric is highlighted in vermillion.  Value labels are placed to
    the right of each bar with enough margin to avoid clipping.

    Args:
        results: ``{name: {y_true, y_pred, metrics, model}}``.
        output_dir: Directory to save PNG and PDF.
        unit: Physical unit appended to MAE/RMSE labels (e.g. "μm").
    """
    unit_str = f" ({unit})" if unit else ""
    metric_keys = ["mae", "rmse", "r2", "pearson_r"]
    metric_labels = [
        f"MAE{unit_str}",
        f"RMSE{unit_str}",
        "R²",
        "Pearson r",
    ]
    n_models = len(results)
    all_labels = [_label(n) for n in results]

    # Sort by MAE ascending — consistent ordering across all panels
    mae_vals = [res["metrics"]["mae"] for res in results.values()]
    sort_order = list(np.argsort(mae_vals))

    fig, axes = plt.subplots(
        1,
        len(metric_keys),
        figsize=(
            3.6 * len(metric_keys),
            max(3.5, 0.55 * n_models + 1.4),
        ),
    )

    for ax, key, mlabel in zip(axes, metric_keys, metric_labels, strict=True):
        vals_all = [res["metrics"][key] for res in results.values()]
        vals = [vals_all[i] for i in sort_order]
        sorted_labels = [all_labels[i] for i in sort_order]

        is_higher_better = key in ("r2", "pearson_r")
        best_idx = (
            int(np.argmax(vals)) if is_higher_better else int(np.argmin(vals))
        )
        colors = [
            _PALETTE[3] if i == best_idx else _PALETTE[0]
            for i in range(len(vals))
        ]
        bars = ax.barh(
            range(n_models),
            vals,
            color=colors,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_yticks(range(n_models))
        ax.set_yticklabels(sorted_labels)
        ax.set_title(mlabel, fontweight="bold")
        ax.invert_yaxis()

        # Set x-limits with margin for value labels
        abs_max = max(abs(v) for v in vals) if vals else 1.0
        if key in ("r2", "pearson_r"):
            ax.set_xlim(
                min(min(vals) - 0.05, -0.02),
                max(vals) + abs_max * 0.35,
            )
        else:
            ax.set_xlim(0, max(vals) + abs_max * 0.30)

        for bar, val, i in zip(bars, vals, range(n_models), strict=True):
            weight = "bold" if i == best_idx else "normal"
            ax.text(
                bar.get_width() + abs_max * 0.03,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}",
                va="center",
                ha="left",
                fontsize=7.5,
                fontweight=weight,
            )

    fig.suptitle(
        "Model comparison (test set)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(w_pad=2.0)
    _save_fig(fig, output_dir / "metrics_comparison.png")


def plot_prediction_distribution(
    results: dict[str, dict],
    output_dir: Path,
    xlabel: str = "Value",
) -> None:
    """KDE curves of predicted vs true distribution per model.

    Kernel density estimates (Gaussian, Scott bandwidth) provide a
    smooth view of how closely the predicted distribution matches the
    ground-truth distribution.  Vertical dashed lines mark the means
    of each distribution.  A close overlap indicates the model
    preserves the population-level distribution.

    Args:
        results: ``{name: {y_true, y_pred, metrics, model}}``.
        output_dir: Directory to save PNG and PDF.
        xlabel: X-axis label (include units).
    """
    lo, hi = _shared_lim(results, pad=8.0)
    x_grid = np.linspace(lo, hi, 400)
    n = len(results)
    fig, axes = _grid_axes(n, cell_w=3.8, cell_h=3.4)

    for ax, (name, res) in zip(axes, results.items(), strict=False):
        y_true = res["y_true"]
        y_pred = res["y_pred"]

        kde_true = stats.gaussian_kde(y_true)
        kde_pred = stats.gaussian_kde(y_pred)
        yt_dens = kde_true(x_grid)
        yp_dens = kde_pred(x_grid)

        ax.fill_between(
            x_grid,
            yt_dens,
            alpha=0.30,
            color=_PALETTE[0],
        )
        ax.plot(
            x_grid,
            yt_dens,
            lw=1.8,
            color=_PALETTE[0],
            label="True",
        )
        ax.fill_between(
            x_grid,
            yp_dens,
            alpha=0.30,
            color=_PALETTE[1],
        )
        ax.plot(
            x_grid,
            yp_dens,
            lw=1.8,
            color=_PALETTE[1],
            linestyle="--",
            label="Predicted",
        )
        # Mean markers
        ax.axvline(
            float(y_true.mean()),
            color=_PALETTE[0],
            lw=1.0,
            linestyle=":",
        )
        ax.axvline(
            float(y_pred.mean()),
            color=_PALETTE[1],
            lw=1.0,
            linestyle=":",
        )
        ax.set_xlabel(xlabel, labelpad=3)
        ax.set_ylabel("Density", labelpad=3)
        ax.set_title(_label(name), fontweight="bold", pad=5)
        ax.set_xlim(lo, hi)
        ax.legend(handlelength=1.5)

    _hide_extra_axes(axes, n)
    fig.suptitle(
        "Predicted vs true distribution — KDE (test set)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(h_pad=2.5, w_pad=2.0)
    _save_fig(fig, output_dir / "prediction_distribution.png")


def plot_bland_altman(
    results: dict[str, dict],
    output_dir: Path,
    unit: str = "",
) -> None:
    """Bland-Altman limits-of-agreement plots for all models.

    Plots the mean of predicted and true values on the x-axis against
    their signed difference (predicted − true) on the y-axis.
    Horizontal lines mark: the mean bias (systematic offset) and the
    95 % limits of agreement (bias ± 1.96 × SD).  A shaded region
    covers the LoA interval.  This is the standard clinical plot for
    evaluating measurement agreement between two methods.

    Args:
        results: ``{name: {y_true, y_pred, metrics, model}}``.
        output_dir: Directory to save PNG and PDF.
        unit: Physical unit string (e.g. ``"μm"``).
    """
    unit_str = f" ({unit})" if unit else ""
    n = len(results)
    fig, axes = _grid_axes(n, cell_w=3.8, cell_h=3.6)

    for ax, (name, res) in zip(axes, results.items(), strict=False):
        means = (res["y_true"] + res["y_pred"]) / 2.0
        diffs = res["y_pred"] - res["y_true"]
        bias = float(diffs.mean())
        sd = float(diffs.std(ddof=1))
        loa_hi = bias + 1.96 * sd
        loa_lo = bias - 1.96 * sd

        # LoA shaded band
        ax.axhspan(
            loa_lo,
            loa_hi,
            alpha=0.09,
            color=_PALETTE[2],
            zorder=0,
        )
        # Reference lines
        ax.axhline(
            0,
            color="#aaaaaa",
            lw=0.9,
            linestyle=":",
            zorder=1,
        )
        ax.axhline(
            bias,
            color="#000000",
            lw=1.6,
            linestyle="-",
            zorder=2,
            label=f"Bias = {bias:+.2f}",
        )
        ax.axhline(
            loa_hi,
            color="#000000",
            lw=1.2,
            linestyle="--",
            zorder=2,
        )
        ax.axhline(
            loa_lo,
            color="#000000",
            lw=1.2,
            linestyle="--",
            zorder=2,
            label=f"LoA ±1.96 SD = [{loa_lo:.1f}, {loa_hi:.1f}]",
        )
        # Scatter
        ax.scatter(
            means,
            diffs,
            s=30,
            alpha=0.75,
            color=_PALETTE[2],
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )
        ax.set_xlabel(f"Mean{unit_str}", labelpad=3)
        ax.set_ylabel(f"Difference (pred − true){unit_str}", labelpad=3)
        ax.set_title(_label(name), fontweight="bold", pad=5)
        # Single legend carries the line key + the numeric bias/LoA; a
        # separate annotation box would collide with it in the same corner.
        ax.legend(fontsize=7, handlelength=1.5, loc="best")

    _hide_extra_axes(axes, n)
    fig.suptitle(
        "Bland-Altman — limits of agreement (test set)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(h_pad=2.5, w_pad=2.0)
    _save_fig(fig, output_dir / "bland_altman.png")


def plot_feature_correlation(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    output_dir: Path,
) -> None:
    """Horizontal bar chart of feature–target Pearson correlations.

    Bars are coloured blue (positive r) or vermillion (negative r).
    Significance is annotated directly on the feature name using APA
    star notation (*, **, ***).  Reference lines at ±0.3 mark the
    conventional threshold for a weak-to-moderate association.

    Args:
        df: DataFrame with features and target (all matched patients).
        feature_cols: Feature column names.
        target_col: Regression target column name.
        output_dir: Directory to save PNG and PDF.
    """
    corr_rows = []
    for col in feature_cols:
        r, p = stats.pearsonr(df[col].values, df[target_col].values)
        corr_rows.append({"feature": col, "r": float(r), "p": float(p)})
    corr_df = pd.DataFrame(corr_rows).sort_values("r").reset_index(drop=True)

    labels = [
        f"{row.feature} {_stars(row.p)}".strip()
        for row in corr_df.itertuples()
    ]
    bar_colors = [_PALETTE[0] if r >= 0 else _PALETTE[3] for r in corr_df["r"]]
    text_colors = ["#333333"] * len(corr_df)

    fig, ax = plt.subplots(figsize=(7.5, max(4, len(corr_df) * 0.48)))
    _corr_bars(
        ax, corr_df["r"].to_numpy(), labels, bar_colors, text_colors, xpad=1.25
    )
    ax.set_xlabel(f"Pearson r with {target_col}")
    ax.set_title(
        f"Feature–target correlation  (n={len(df)},"
        f" * p<.05  ** p<.01  *** p<.001)",
        fontweight="bold",
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save_fig(fig, output_dir / "feature_correlation.png")


# ── Feature selection ─────────────────────────────────────────────────


def select_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    min_abs_r: float = 0.10,
    max_collinear_r: float = 0.85,
    alpha: float = 0.05,
) -> tuple[list[str], pd.DataFrame]:
    """Two-step feature selection on training data only.

    **Step 1 — univariate filter**: drop features whose Pearson |r|
    with the target is below *min_abs_r* or whose p-value is ≥
    *alpha*.

    **Step 2 — collinearity pruning**: iterate surviving features in
    descending |r_target| order; drop any feature that correlates
    with an already-accepted feature at |r| ≥ *max_collinear_r*.
    This greedy strategy retains whichever member of a collinear pair
    has the stronger target association.

    Args:
        X_train: ``(n_train, n_features)`` training feature matrix.
        y_train: ``(n_train,)`` training target vector.
        feature_names: Feature column names (length ``n_features``).
        min_abs_r: Minimum |Pearson r| with target to pass step 1.
        max_collinear_r: Pairwise |r| threshold for step 2.
        alpha: Maximum p-value to pass step 1.

    Returns:
        ``(selected_names, stats_df)`` where ``stats_df`` has columns
        ``feature``, ``r_target``, ``p_value``, ``status``
        (``'kept'``, ``'low_correlation'``, or ``'collinear'``).
    """
    n = len(feature_names)
    r_vals = np.zeros(n)
    p_vals = np.zeros(n)
    for i in range(n):
        r, p = stats.pearsonr(X_train[:, i], y_train)
        r_vals[i] = float(r)
        p_vals[i] = float(p)

    pass_mask = (np.abs(r_vals) >= min_abs_r) & (p_vals < alpha)
    pass_idx = np.where(pass_mask)[0]

    statuses = [
        "low_correlation" if not pass_mask[i] else "pending" for i in range(n)
    ]

    sorted_pass = pass_idx[np.argsort(-np.abs(r_vals[pass_idx]))]
    kept_idx: list[int] = []

    for i in sorted_pass:
        collinear = any(
            abs(float(stats.pearsonr(X_train[:, i], X_train[:, j])[0]))
            >= max_collinear_r
            for j in kept_idx
        )
        if collinear:
            statuses[i] = "collinear"
        else:
            statuses[i] = "kept"
            kept_idx.append(i)

    selected = [feature_names[i] for i in kept_idx]
    n_low = statuses.count("low_correlation")
    n_coll = statuses.count("collinear")

    logger.info(
        f"Feature selection: {len(selected)} kept, "
        f"{n_low} dropped (low correlation), "
        f"{n_coll} dropped (collinear)."
    )
    for name in selected:
        i = feature_names.index(name)
        logger.info(f"  + {name}: r={r_vals[i]:+.3f}, p={p_vals[i]:.3f}")

    stats_df = pd.DataFrame(
        {
            "feature": feature_names,
            "r_target": r_vals.tolist(),
            "p_value": p_vals.tolist(),
            "status": statuses,
        }
    )
    return selected, stats_df


def plot_feature_selection(
    stats_df: pd.DataFrame,
    output_dir: Path,
    target_col: str = "target",
) -> None:
    """Horizontal bar chart of feature–target correlations coloured by
    selection status: kept (blue), collinear (amber), low correlation
    (grey).  Each bar is annotated with its r value.  The ±0.3
    threshold line and a zero reference are included.

    Args:
        stats_df: Output of :func:`select_features`.
        output_dir: Directory to save PNG and PDF.
        target_col: Target name for axis label.
    """
    df = stats_df.sort_values("r_target").reset_index(drop=True)
    status_color = {
        "kept": _PALETTE[0],
        "collinear": _PALETTE[1],
        "low_correlation": "#bbbbbb",
    }
    bar_colors = [status_color.get(s, "#bbbbbb") for s in df["status"]]
    text_colors = [
        "#333333" if s == "kept" else "#888888" for s in df["status"]
    ]

    fig, ax = plt.subplots(figsize=(7.5, max(4.5, len(df) * 0.48)))
    _corr_bars(
        ax,
        df["r_target"].to_numpy(),
        list(df["feature"]),
        bar_colors,
        text_colors,
        xpad=1.30,
    )
    ax.set_xlabel(f"Pearson r with {target_col}")
    ax.set_title("Feature selection", fontweight="bold")

    legend_handles = [
        Patch(facecolor=_PALETTE[0], label="Kept"),
        Patch(facecolor=_PALETTE[1], label="Dropped (collinear)"),
        Patch(
            facecolor="#bbbbbb",
            label="Dropped (|r| < 0.10 or p ≥ 0.05)",
        ),
    ]
    ax.legend(handles=legend_handles, fontsize=8, loc="lower right")
    fig.tight_layout()
    _save_fig(fig, output_dir / "feature_selection.png")


# ── Regression runner ─────────────────────────────────────────────────


def run_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, dict]:
    """Fit all models in ``MODELS`` and compute test-set metrics.

    Features are StandardScaler-normalised internally; the scaler
    is fit on training data only.

    Args:
        X_train: ``(n_train, n_features)``.
        y_train: ``(n_train,)``.
        X_test: ``(n_test, n_features)``.
        y_test: ``(n_test,)``.

    Returns:
        ``{model_name: {y_true, y_pred, metrics, model}}``.
    """
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    results: dict[str, dict] = {}
    for name, model in MODELS.items():
        model.fit(X_tr, y_train)
        y_pred = np.asarray(model.predict(X_te)).ravel()
        metrics = compute_regression_metrics(y_test, y_pred)
        results[name] = {
            "y_true": y_test,
            "y_pred": y_pred,
            "metrics": metrics,
            "model": model,
        }
    return results
