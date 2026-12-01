"""Publication-quality pipeline and architecture diagrams.

Grayscale, American English.  All *semantic* content — the class layout,
input resolution, normalisation, the architecture stages, and even the
post-processing steps (read from the real pipeline config) — comes from
Hydra, so the diagrams follow the configured model/dataset with no code
edits.  Only the drawing geometry and grayscale palette live here.

Run:
    uv run src/reporting/make_diagrams.py
    uv run src/reporting/make_diagrams.py diagrams=<other_model>

Outputs three PNG + PDF pairs to ``<diagrams.output_dir>``:
  1_preprocessing_pipeline.*
  2_model_architecture.*
  3_postprocessing_pipeline.*
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, cast

import hydra
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
from omegaconf import DictConfig, OmegaConf

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
    }
)

SAVE: dict[str, Any] = dict(dpi=300, bbox_inches="tight", pad_inches=0.15)

# ---------------------------------------------------------------------------
# Grayscale palette
# ---------------------------------------------------------------------------
DARK = "#1A1A1A"  # near-black  — main text, titles
BORDER = "#2E2E2E"  # box borders
G_D4 = "#4A4A4A"  # very dark   — strong borders, bottleneck label
G_D3 = "#6A6A6A"  # dark gray   — bottleneck fill
G_D2 = "#9A9A9A"  # medium gray — encoder fill
G_D1 = "#C8C8C8"  # medium-light — decoder fill, normalize
G_D0 = "#E2E2E2"  # light gray  — shared / neutral steps
G_INP = "#F4F4F4"  # very light  — input / output boxes
WHITE = "#FFFFFF"
ARROW = "#3A3A3A"  # flow arrows
SKIP = "#6A6A6A"  # skip-connection arrows (dashed)

# Grayscale ramp used to colour the class legend (cycles for > 3 classes).
_CLASS_FILLS = [G_INP, G_D1, G_D3, G_D2, G_D0]
_CLASS_TEXTS = [DARK, DARK, WHITE, WHITE, DARK]

# Architecture block-size ramps (visual only). Unknown values interpolate.
_HH = {224: 7.5, 112: 5.5, 56: 4.0, 28: 2.8, 14: 1.8}
_WW = {3: 0.28, 64: 0.55, 128: 0.70, 256: 0.85, 512: 1.00, 1024: 1.15}


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------


def _box(
    ax,
    cx,
    cy,
    w,
    h,
    text,
    fc,
    tc=DARK,
    fs=8.5,
    fw="bold",
    ec=BORDER,
    lw=1.2,
    z=3,
    ls="-",
):
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.07",
            fc=fc,
            ec=ec,
            lw=lw,
            zorder=z,
            linestyle=ls,
        )
    )
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=tc,
        fontweight=fw,
        zorder=z + 1,
        linespacing=1.4,
        multialignment="center",
    )


def _arr(ax, x0, y0, x1, y1, color=ARROW, lw=1.5, ls="-", hw=0.20, hl=0.18):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle=f"->,head_width={hw},head_length={hl}",
            color=color,
            lw=lw,
            linestyle=ls,
        ),
        zorder=2,
    )


def _txt(
    ax,
    x,
    y,
    t,
    color=G_D4,
    fs=7.5,
    ha="center",
    va="center",
    style="italic",
    fw="normal",
):
    ax.text(
        x,
        y,
        t,
        ha=ha,
        va=va,
        fontsize=fs,
        color=color,
        style=style,
        fontweight=fw,
    )


def _ramp(
    value: int,
    table: dict[int, float],
    present: list[int],
    lo_out: float,
    hi_out: float,
) -> float:
    """Return the styling size for *value*, interpolating if unknown."""
    if value in table:
        return table[value]
    lo, hi = min(present), max(present)
    if hi == lo:
        return (lo_out + hi_out) / 2
    t = (math.log2(value) - math.log2(lo)) / (math.log2(hi) - math.log2(lo))
    return lo_out + t * (hi_out - lo_out)


# ===========================================================================
# DIAGRAM 1 — Preprocessing pipeline  (two-track: image + mask)
# ===========================================================================


def _make_preprocessing(cfg: DictConfig, out: Path) -> None:  # noqa: PLR0915
    channels = int(cfg.input.channels)
    res = int(cfg.input.resolution)
    mean = float(cfg.input.normalize.mean)
    std = float(cfg.input.normalize.std)
    classes = cast(
        "list[dict[str, Any]]",
        OmegaConf.to_container(cfg.classes, resolve=True),
    )
    augmentations = list(cfg.preprocessing.augmentations)

    raw_values = ", ".join(str(c["raw"]) for c in classes)
    encoder_lines = "\n".join(
        f"{c['raw']}  →  {c['value']}  ({c['name']})" for c in classes
    )

    fig, ax = plt.subplots(figsize=(10.5, 14.5))
    ax.set_xlim(0, 10.5)
    ax.axis("off")
    ax.set_title(
        "Preprocessing Pipeline",
        fontsize=13,
        fontweight="bold",
        pad=12,
        color=DARK,
    )

    LX = 2.8  # left track center  (image)
    RX = 7.7  # right track center (mask)
    MX = 5.25  # full-width center
    SW = 4.2  # single-column box width
    FW = 9.6  # full-width box width
    GAP = 0.42  # vertical gap between blocks

    y = 0.45

    _txt(
        ax, LX, y, "Image track", color=DARK, fs=9.5, fw="bold", style="normal"
    )
    _txt(
        ax,
        RX,
        y,
        "Mask (label) track",
        color=DARK,
        fs=9.5,
        fw="bold",
        style="normal",
    )
    ax.plot([MX, MX], [y + 0.25, 999], color=G_D1, lw=0.8, ls="--", zorder=1)
    y += 0.55

    # ── Step 1 — Input sources ──────────────────────────────────────────
    h_inp = 1.9
    _box(
        ax,
        LX,
        y + h_inp / 2,
        SW,
        h_inp,
        f"Image  (TIFF)\nRGB, variable size\n"
        f"÷ 255  →  float32 [{channels}, H, W]",
        G_INP,
        DARK,
        fs=7.8,
    )
    _box(
        ax,
        RX,
        y + h_inp / 2,
        SW,
        h_inp,
        f"Mask  (TIFF)\nannotation, variable size\n"
        f"pixel values ∈ {{{raw_values}}}",
        G_INP,
        DARK,
        fs=7.8,
    )
    img_bot = y + h_inp
    y += h_inp + GAP

    # ── Step 2 — SingleChannelEncoder  (mask track only) ────────────────
    h_sce = 1.55 + 0.32 * len(classes)
    _box(
        ax,
        RX,
        y + h_sce / 2,
        SW,
        h_sce,
        "Single Channel Encoder\n(mask only)\n\n" + encoder_lines,
        G_D0,
        DARK,
        fs=7.8,
    )
    sce_top, sce_bot = y, y + h_sce
    y += h_sce + GAP

    # ── Step 3 — Resize  (shared) ───────────────────────────────────────
    h_res = 1.0
    _box(
        ax,
        MX,
        y + h_res / 2,
        FW,
        h_res,
        f"Resize  {res} × {res}",
        G_D0,
        DARK,
        fs=9.0,
    )
    resize_top, resize_bot = y, y + h_res
    y += h_res + GAP

    # ── Step 4 — Training augmentations  (shared, dashed border) ────────
    aug_y0 = y
    header_h = 0.60
    _txt(
        ax,
        MX,
        y + header_h / 2,
        "Training Augmentations",
        color=DARK,
        fs=8.8,
        style="normal",
        fw="bold",
    )
    y += header_h + 0.18

    AH, AG, AW = 0.82, 0.26, 4.1
    for i in range(0, len(augmentations), 2):
        cy = y + AH / 2
        _box(ax, LX, cy, AW, AH, augmentations[i], G_D1, DARK, fs=7.8)
        if i + 1 < len(augmentations):
            _box(ax, RX, cy, AW, AH, augmentations[i + 1], G_D1, DARK, fs=7.8)
        y += AH + AG
    y -= AG
    y += 0.20

    aug_y1 = y
    pad_aug = 0.22
    ax.add_patch(
        FancyBboxPatch(
            (MX - FW / 2 + 0.06, aug_y0 - pad_aug),
            FW - 0.12,
            (aug_y1 - aug_y0) + pad_aug * 2,
            boxstyle="round,pad=0.10",
            fc="none",
            ec=G_D4,
            lw=1.8,
            linestyle="--",
            zorder=1,
        )
    )
    xb = MX + FW / 2 + 0.14
    yt = aug_y0 - pad_aug - 0.06
    yb = aug_y1 + pad_aug + 0.06
    ax.plot(
        [xb, xb + 0.26, xb + 0.26, xb],
        [yt, yt, yb, yb],
        color=G_D4,
        lw=2.0,
        solid_capstyle="round",
        zorder=5,
    )
    _txt(
        ax,
        xb + 0.60,
        (yt + yb) / 2,
        "Training\nonly",
        color=G_D4,
        fs=8.5,
        ha="left",
        style="normal",
        fw="bold",
    )

    aug_bot = aug_y1 + pad_aug
    y = aug_bot + GAP

    # ── Step 5 — Normalize  (image track only) ──────────────────────────
    h_norm = 1.1
    _box(
        ax,
        LX,
        y + h_norm / 2,
        SW,
        h_norm,
        f"Normalize\nμ = {mean:g},   σ = {std:g}",
        G_D0,
        DARK,
        fs=8.5,
    )
    _txt(
        ax,
        RX,
        y + h_norm / 2,
        "(no normalization)",
        color=G_D4,
        fs=8.0,
        style="italic",
    )
    norm_top, norm_bot = y, y + h_norm
    y += h_norm + GAP

    # ── Step 6 — Output tensors ─────────────────────────────────────────
    h_out = 1.1
    _box(
        ax,
        LX,
        y + h_out / 2,
        SW,
        h_out,
        f"Image Tensor\n{channels} × {res} × {res}",
        G_D2,
        WHITE,
        fs=9.0,
    )
    _box(
        ax,
        RX,
        y + h_out / 2,
        SW,
        h_out,
        f"Mask Tensor\n1 × {res} × {res}",
        G_D2,
        WHITE,
        fs=9.0,
    )
    y += h_out

    # ── Arrows ──────────────────────────────────────────────────────────
    _arr(ax, LX, img_bot + 0.05, LX, resize_top - 0.05)
    _arr(ax, RX, img_bot + 0.05, RX, sce_top - 0.05)
    _arr(ax, RX, sce_bot + 0.05, RX, resize_top - 0.05)
    _arr(ax, MX, resize_bot + 0.05, MX, aug_y0 - pad_aug - 0.08)
    _arr(ax, LX, aug_bot + 0.05, LX, norm_top - 0.05)
    _arr(ax, RX, aug_bot + 0.05, RX, y - h_out - 0.05)
    _arr(ax, LX, norm_bot + 0.05, LX, y - h_out - 0.05)

    ax.set_ylim(y + 0.55, -0.35)
    fig.savefig(out / "1_preprocessing_pipeline.png", **SAVE)
    fig.savefig(out / "1_preprocessing_pipeline.pdf", **SAVE)
    print(f"  OK  1_preprocessing_pipeline  -> {out}")
    plt.close(fig)


# ===========================================================================
# DIAGRAM 2 — Architecture  (classic U-Net visual style)
# ===========================================================================


def _make_architecture(cfg: DictConfig, out: Path) -> None:  # noqa: PLR0915
    arch = cfg.architecture
    stages = cast(
        "list[list[Any]]", OmegaConf.to_container(arch.stages, resolve=True)
    )
    skip_pairs = cast(
        "list[list[int]]",
        OmegaConf.to_container(arch.skip_pairs, resolve=True),
    )

    fig, ax = plt.subplots(figsize=(20, 10))
    ax.set_xlim(-0.5, 18.0)
    ax.set_ylim(-1.8, 9.8)
    ax.axis("off")
    ax.set_title(
        str(arch.title), fontsize=13, fontweight="bold", color=DARK, pad=14
    )

    y_base = 0.0
    all_res = [int(s[2]) for s in stages]
    all_ch = [int(s[1]) for s in stages]

    FILL = {"io": G_INP, "encoder": G_D2, "bottleneck": G_D3, "decoder": G_D1}

    N = len(stages)
    X_STEP = 1.65
    xs = [0.9 + i * X_STEP for i in range(N)]
    block_geom = []

    for i, (lbl, ch, res, btype) in enumerate(stages):
        x = xs[i]
        h = _ramp(int(res), _HH, all_res, 1.8, 7.5)
        w = _ramp(int(ch), _WW, all_ch, 0.28, 1.15)
        rect = plt.Rectangle(
            (x - w / 2, y_base),
            w,
            h,
            fc=FILL.get(btype, G_D2),
            ec=BORDER,
            lw=1.4,
            zorder=3,
        )
        ax.add_patch(rect)
        ax.text(
            x,
            y_base + h + 0.20,
            str(ch),
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=DARK,
            zorder=4,
        )
        ax.text(
            x,
            y_base - 0.28,
            f"{res}²",
            ha="center",
            va="top",
            fontsize=6.5,
            color=G_D4,
            zorder=4,
        )
        if lbl:
            ax.text(
                x,
                y_base + h / 2,
                lbl,
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color=DARK,
                rotation=90,
                zorder=4,
            )
        block_geom.append((x, w, h))

    # ── Flow arrows between consecutive blocks ──────────────────────────
    for i in range(N - 1):
        x0, w0, h0 = block_geom[i]
        x1, w1, h1 = block_geom[i + 1]
        ax.annotate(
            "",
            xy=(x1 - w1 / 2 - 0.05, y_base + h1 / 2),
            xytext=(x0 + w0 / 2 + 0.05, y_base + h0 / 2),
            arrowprops=dict(
                arrowstyle="->,head_width=0.16,head_length=0.14",
                color=ARROW,
                lw=1.5,
            ),
            zorder=2,
        )

    # ── Skip connections ────────────────────────────────────────────────
    for enc_i, dec_i in skip_pairs:
        x_e, w_e, h_e = block_geom[enc_i]
        x_d, w_d, _ = block_geom[dec_i]
        skip_y = y_base + h_e
        ax.annotate(
            "",
            xy=(x_d - w_d / 2 - 0.05, skip_y),
            xytext=(x_e + w_e / 2 + 0.05, skip_y),
            arrowprops=dict(
                arrowstyle="->,head_width=0.14,head_length=0.12",
                color=SKIP,
                lw=1.3,
                linestyle="--",
            ),
            zorder=2,
        )

    top_h = _ramp(max(all_res), _HH, all_res, 1.8, 7.5)
    if skip_pairs:
        s0 = skip_pairs[0]
        ax.text(
            (xs[s0[0]] + xs[s0[1]]) / 2,
            top_h + 0.52,
            "skip connections",
            ha="center",
            va="bottom",
            fontsize=8,
            color=SKIP,
            style="italic",
            zorder=4,
        )

    # ── Stage-type bands (Encoder / Bottleneck / Decoder) ───────────────
    band_y = -0.70
    enc_idx = [i for i, s in enumerate(stages) if s[3] == "encoder"]
    dec_idx = [i for i, s in enumerate(stages) if s[3] == "decoder"]
    bn_idx = [i for i, s in enumerate(stages) if s[3] == "bottleneck"]

    def _band(idxs: list[int], label: str) -> None:
        if not idxs:
            return
        xl = block_geom[idxs[0]][0] - block_geom[idxs[0]][1] / 2 - 0.10
        xr = block_geom[idxs[-1]][0] + block_geom[idxs[-1]][1] / 2 + 0.10
        if len(idxs) > 1:
            ax.annotate(
                "",
                xy=(xr, band_y),
                xytext=(xl, band_y),
                arrowprops=dict(arrowstyle="<->", color=G_D4, lw=1.0),
            )
        ax.text(
            (xl + xr) / 2,
            band_y - 0.35,
            label,
            ha="center",
            va="top",
            fontsize=7.8,
            color=G_D4,
            style="italic",
        )

    _band(enc_idx, "Encoder")
    _band(dec_idx, "Decoder")
    for i in bn_idx:
        ax.text(
            block_geom[i][0],
            band_y - 0.35,
            "Bottleneck",
            ha="center",
            va="top",
            fontsize=7.8,
            color=G_D4,
            style="italic",
        )

    # ── Legend ──────────────────────────────────────────────────────────
    handles = [
        mpatches.Patch(fc=G_INP, ec=BORDER, label="Input / Output"),
        mpatches.Patch(fc=G_D2, ec=BORDER, label="Encoder"),
        mpatches.Patch(fc=G_D3, ec=BORDER, label="Bottleneck"),
        mpatches.Patch(fc=G_D1, ec=BORDER, label="Decoder"),
        mlines.Line2D(
            [], [], color=ARROW, lw=1.5, label=str(arch.flow_legend)
        ),
        mlines.Line2D(
            [],
            [],
            color=SKIP,
            lw=1.3,
            ls="--",
            label="Skip connection  (copy & concat)",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        fontsize=8,
        title="Legend",
        title_fontsize=9,
        frameon=True,
        framealpha=0.96,
        edgecolor=BORDER,
    )

    fig.text(
        0.5,
        0.005,
        str(arch.block_note),
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=G_D4,
        style="italic",
    )

    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out / "2_model_architecture.png", **SAVE)
    fig.savefig(out / "2_model_architecture.pdf", **SAVE)
    print(f"  OK  2_model_architecture      -> {out}")
    plt.close(fig)


# ===========================================================================
# DIAGRAM 3 — Post-processing pipeline (steps read from the real config)
# ===========================================================================


def _format_pp_step(name: str, init: dict | None) -> str:
    """Human-readable label for one post-processing pipeline entry."""
    init = dict(init or {})
    if name == "MorphologicalOperations" and init.get("operation"):
        title = f"Morphological {str(init['operation']).capitalize()}"
    else:
        title = re.sub(r"(?<!^)(?=[A-Z])", " ", name)

    parts: list[str] = []
    if init.get("min_size") is not None:
        parts.append(f"min_size = {init['min_size']} px")
    if init.get("connectivity") is not None:
        parts.append(f"{'4' if init['connectivity'] == 1 else '8'}-connected")
    if init.get("kernel_size") is not None:
        k = init["kernel_size"]
        parts.append(f"{k}×{k} kernel")
    if init.get("iterations") is not None:
        it = init["iterations"]
        parts.append(f"{it} iteration" + ("s" if it != 1 else ""))
    if init.get("min_hole_size") is not None:
        parts.append(f"min hole = {init['min_hole_size']} px")

    detail = "  ·  ".join(parts)
    return f"{title}\n{detail}" if detail else title


def _make_postprocessing(
    cfg: DictConfig, pipeline_cfg: Any, out: Path
) -> None:
    res = int(cfg.input.resolution)
    channels = int(cfg.input.channels)
    classes = cast(
        "list[dict[str, Any]]",
        OmegaConf.to_container(cfg.classes, resolve=True),
    )
    pipeline = cast(
        "list[dict[str, Any]]",
        OmegaConf.to_container(pipeline_cfg, resolve=True) or [],
    )

    fig, ax = plt.subplots(figsize=(6.5, 12))
    ax.set_xlim(0, 10)
    ax.axis("off")
    ax.set_title(
        "Post-processing Pipeline",
        fontsize=13,
        fontweight="bold",
        pad=12,
        color=DARK,
    )

    CX, BW, GAP = 5.0, 7.6, 0.45
    y = 0.5
    positions: list[tuple[float, float]] = []

    def _step(text: str, fc: str, tc: str, h: float) -> None:
        nonlocal y
        cy = y + h / 2
        _box(ax, CX, cy, BW, h, text, fc, tc, fs=8.5)
        positions.append((cy, h))
        y += h + GAP

    _step(f"Model Output\n{channels} × {res} × {res}", G_INP, DARK, 1.1)
    _step("Argmax", G_D0, DARK, 1.1)
    _step(f"Segmentation Mask\n{res} × {res}", G_INP, DARK, 1.1)

    pp_start = y
    for item in pipeline:
        label = _format_pp_step(item["name"], item.get("init"))
        h = 1.1 + 0.35 * label.count("\n")
        _step(label, G_D1, DARK, h)
    pp_end = y - GAP

    _step(f"Refined Mask\n{res} × {res}", G_D2, WHITE, 1.1)

    for (cy0, h0), (cy1, h1) in zip(
        positions[:-1], positions[1:], strict=False
    ):
        _arr(ax, CX, cy0 + h0 / 2 + 0.05, CX, cy1 - h1 / 2 - 0.05)

    # Bracket spanning the morphological pipeline steps
    if pipeline:
        xb = CX + BW / 2 + 0.12
        yt, yb = pp_start - 0.10, pp_end + 0.10
        ax.plot(
            [xb, xb + 0.28, xb + 0.28, xb],
            [yt, yt, yb, yb],
            color=G_D4,
            lw=2.0,
            solid_capstyle="round",
            zorder=5,
        )
        _txt(
            ax,
            xb + 0.64,
            (yt + yb) / 2,
            "Morphological\npipeline",
            color=G_D4,
            fs=8.5,
            ha="left",
            style="normal",
            fw="bold",
        )

    # Class legend
    leg_y = y + 0.50
    n = len(classes)
    for k, c in enumerate(classes):
        fc = _CLASS_FILLS[k % len(_CLASS_FILLS)]
        tc = _CLASS_TEXTS[k % len(_CLASS_TEXTS)]
        _box(
            ax,
            CX - 2.5 + k * 2.5,
            leg_y + 0.52,
            2.2,
            0.9,
            f"Class {c['value']}\n{c['name']}",
            fc,
            tc,
            fs=8.0,
        )
    _txt(
        ax,
        CX,
        leg_y - 0.08,
        "Output classes",
        color=G_D4,
        fs=8.0,
        style="normal",
        fw="bold",
    )
    del n

    ax.set_ylim(leg_y + 1.25, -0.4)
    fig.savefig(out / "3_postprocessing_pipeline.png", **SAVE)
    fig.savefig(out / "3_postprocessing_pipeline.pdf", **SAVE)
    print(f"  OK  3_postprocessing_pipeline  -> {out}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


@hydra.main(
    config_path="../../conf", config_name="make_diagrams", version_base=None
)
def main(cfg: DictConfig) -> None:
    out = Path(cfg.diagrams.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Generating diagrams -> {out.resolve()}\n")
    _make_preprocessing(cfg.diagrams, out)
    _make_architecture(cfg.diagrams, out)
    _make_postprocessing(cfg.diagrams, cfg.postprocessing.get("pipeline"), out)
    print("\nDone.")


if __name__ == "__main__":
    main()
