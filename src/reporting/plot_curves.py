"""Plot training curves from extracted CSVs for a configured set of runs.

Produces, under ``<plots_dir>`` (PNG @300 dpi + PDF):
  - per-run panels (train vs val) for every configured metric;
  - a per-run loss-only figure;
  - cross-run comparison figures (train / val) per metric;
  - a grand panel (all metrics x both splits);
  - learning-rate curves (per-run + composed), tag auto-detected.

The run set, labels, checkpoint epochs, metrics and I/O directories all
come from ``conf/reporting/curves`` — nothing is hardcoded.

Usage:
    uv run src/plot_curves.py
    uv run src/plot_curves.py curves.plots_dir=outputs/my_plots
"""

from __future__ import annotations

from pathlib import Path

import hydra
from loguru import logger
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from omegaconf import DictConfig
import pandas as pd

# ── Publication style ──────────────────────────────────────────────────
_PUB_RC: dict = {
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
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
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
}

# Wong (2011) colorblind-safe palette — same as regression_utils.py
_PALETTE = [
    "#0072B2",  # blue
    "#E69F00",  # amber
    "#009E73",  # teal
    "#D55E00",  # vermillion
    "#CC79A7",  # pink
    "#56B4E9",  # sky blue
]


# ── Helpers ────────────────────────────────────────────────────────────


def _load(csv_dir: Path, run_key: str, tag: str) -> pd.DataFrame | None:
    p = csv_dir / f"{run_key}__{tag}.csv"
    return pd.read_csv(p) if p.exists() else None


def _find_lr(csv_dir: Path, run_key: str) -> pd.DataFrame | None:
    """Return the run's learning-rate curve, whatever the optimiser tag."""
    matches = sorted(csv_dir.glob(f"{run_key}__lr*.csv"))
    return pd.read_csv(matches[0]) if matches else None


def _savefig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _add_ckpt(ax: plt.Axes, epoch: int | None, color: str = "#555555") -> None:
    if epoch is not None:
        ax.axvline(epoch, color=color, lw=0.9, ls="--", alpha=0.7, zorder=1)


def _style(ax: plt.Axes, xlabel: str = "Epoch", ylabel: str = "") -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=6))
    ax.tick_params(length=3)


@hydra.main(
    config_path="../../conf", config_name="plot_curves", version_base=None
)
def main(cfg: DictConfig) -> None:
    matplotlib.rcParams.update(_PUB_RC)

    csv_dir = Path(cfg.curves.csv_dir)
    out_dir = Path(cfg.curves.plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ordered run list: (key, label, checkpoint_epoch)
    runs = [
        (
            key,
            run.get("label", key),
            run.get("checkpoint_epoch", None),
        )
        for key, run in cfg.curves.runs.items()
    ]
    metrics = list(cfg.curves.metrics.items())  # (metric_key, label)

    # Per-run panels (train vs val, one metric per panel)
    for run_key, label, ckpt in runs:
        fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
        fig.suptitle(
            f"{label} — training curves",
            fontsize=12,
            fontweight="bold",
            y=1.01,
        )
        axes = axes.flatten()
        for idx, (mkey, mlabel) in enumerate(metrics):
            ax = axes[idx]
            train_df = _load(csv_dir, run_key, f"train_{mkey}")
            val_df = _load(csv_dir, run_key, f"val_{mkey}")
            plotted = False
            if train_df is not None:
                ax.plot(
                    train_df["step"],
                    train_df["value"],
                    color=_PALETTE[0],
                    lw=1.5,
                    label="Train",
                    zorder=3,
                )
                plotted = True
            if val_df is not None:
                ax.plot(
                    val_df["step"],
                    val_df["value"],
                    color=_PALETTE[1],
                    lw=1.5,
                    label="Validation",
                    zorder=3,
                )
                plotted = True
            if plotted and ckpt is not None:
                _add_ckpt(ax, ckpt)
                ax.annotate(
                    f"ckpt {ckpt}",
                    xy=(ckpt, ax.get_ylim()[0]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7,
                    color="#555555",
                )
            _style(ax, ylabel=mlabel)
            ax.set_title(mlabel)
            if plotted:
                ax.legend(loc="best", handlelength=1.4)
        fig.tight_layout()
        _savefig(fig, out_dir, f"individual__{run_key}")
        logger.info(f"Saved individual__{run_key}")

    # Per-run loss-only
    for run_key, label, ckpt in runs:
        train_df = _load(csv_dir, run_key, "train_loss")
        val_df = _load(csv_dir, run_key, "val_loss")
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        if train_df is not None:
            ax.plot(
                train_df["step"],
                train_df["value"],
                color=_PALETTE[0],
                lw=1.5,
                label="Train",
            )
        if val_df is not None:
            ax.plot(
                val_df["step"],
                val_df["value"],
                color=_PALETTE[1],
                lw=1.5,
                label="Validation",
            )
        _add_ckpt(ax, ckpt)
        ax.set_title(f"{label} — loss")
        _style(ax, ylabel="Loss")
        ax.legend(handlelength=1.4)
        fig.tight_layout()
        _savefig(fig, out_dir, f"loss__{run_key}")

    # Cross-run comparison, one figure per metric
    for mkey, mlabel in metrics:
        fig, (ax_tr, ax_val) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        fig.suptitle(f"{mlabel} — all models", fontsize=12, fontweight="bold")
        for idx, (run_key, label, ckpt) in enumerate(runs):
            color = _PALETTE[idx % len(_PALETTE)]
            train_df = _load(csv_dir, run_key, f"train_{mkey}")
            val_df = _load(csv_dir, run_key, f"val_{mkey}")
            if train_df is not None:
                ax_tr.plot(
                    train_df["step"],
                    train_df["value"],
                    color=color,
                    lw=1.5,
                    label=label,
                )
                _add_ckpt(ax_tr, ckpt, color=color)
            if val_df is not None:
                ax_val.plot(
                    val_df["step"],
                    val_df["value"],
                    color=color,
                    lw=1.5,
                    label=label,
                )
                _add_ckpt(ax_val, ckpt, color=color)
        ax_tr.set_title("Train")
        ax_val.set_title("Validation")
        _style(ax_tr, ylabel=mlabel)
        _style(ax_val, ylabel="")
        ax_tr.legend(handlelength=1.4)
        ax_val.legend(handlelength=1.4)
        fig.tight_layout()
        _savefig(fig, out_dir, f"comparison__{mkey}")

    # Grand panel: all metrics x both splits
    fig, axes = plt.subplots(
        len(metrics),
        2,
        figsize=(10, 3.25 * len(metrics)),
        sharey="row",
        squeeze=False,
    )
    fig.suptitle(
        "All models — training and validation curves",
        fontsize=13,
        fontweight="bold",
        y=1.005,
    )
    for row, (mkey, mlabel) in enumerate(metrics):
        ax_tr, ax_val = axes[row, 0], axes[row, 1]
        for idx, (run_key, label, ckpt) in enumerate(runs):
            color = _PALETTE[idx % len(_PALETTE)]
            train_df = _load(csv_dir, run_key, f"train_{mkey}")
            val_df = _load(csv_dir, run_key, f"val_{mkey}")
            if train_df is not None:
                ax_tr.plot(
                    train_df["step"],
                    train_df["value"],
                    color=color,
                    lw=1.4,
                    label=label,
                )
                _add_ckpt(ax_tr, ckpt, color=color)
            if val_df is not None:
                ax_val.plot(
                    val_df["step"],
                    val_df["value"],
                    color=color,
                    lw=1.4,
                    label=label,
                )
                _add_ckpt(ax_val, ckpt, color=color)
        _style(ax_tr, ylabel="")
        _style(ax_val, ylabel="")
        ax_tr.set_ylabel(mlabel)
        if row == 0:
            ax_tr.set_title("Train", fontsize=10, fontweight="bold")
            ax_val.set_title("Validation", fontsize=10, fontweight="bold")
        if row < len(metrics) - 1:
            ax_tr.set_xticklabels([])
            ax_val.set_xticklabels([])
        else:
            ax_tr.set_xlabel("Epoch")
            ax_val.set_xlabel("Epoch")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(runs),
        fontsize=9,
        framealpha=0.88,
        edgecolor="#cccccc",
        bbox_to_anchor=(0.5, -0.025),
    )
    fig.tight_layout()
    _savefig(fig, out_dir, "grand_panel__all_metrics")

    # Learning-rate curves (per-run + composed)
    for run_key, label, ckpt in runs:
        lr_df = _find_lr(csv_dir, run_key)
        if lr_df is None:
            logger.warning(f"[{run_key}] no LR curve found — skipping")
            continue
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.semilogy(lr_df["step"], lr_df["value"], color=_PALETTE[0], lw=1.5)
        _add_ckpt(ax, ckpt)
        ax.set_title(f"{label} — learning rate")
        _style(ax, ylabel="Learning rate (log scale)")
        fig.tight_layout()
        _savefig(fig, out_dir, f"lr__{run_key}")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for idx, (run_key, label, ckpt) in enumerate(runs):
        lr_df = _find_lr(csv_dir, run_key)
        if lr_df is None:
            continue
        color = _PALETTE[idx % len(_PALETTE)]
        ax.semilogy(
            lr_df["step"], lr_df["value"], color=color, lw=1.5, label=label
        )
        _add_ckpt(ax, ckpt, color=color)
    ax.set_title("Learning rate — all models")
    _style(ax, ylabel="Learning rate (log scale)")
    ax.legend(handlelength=1.4)
    fig.tight_layout()
    _savefig(fig, out_dir, "comparison__lr")

    logger.success(f"All plots written to {out_dir}")


if __name__ == "__main__":
    main()
