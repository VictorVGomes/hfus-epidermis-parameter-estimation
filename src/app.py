"""Streamlit demo: skin-ultrasound segmentation + biomarker estimation.

Single page.  Pick one of the three segmentation models, feed it images
(upload files or point at a folder), and get, per image:

  * the raw image side-by-side with the predicted segmentation;
  * a vertical line at the epidermis column whose height is closest to the
    layer's mean height, labelled with the predicted thickness (μm);
  * a square patch of the epidermis, zoomed in, labelled with the
    predicted echogenicity (a.u.);
  * a searchable library (gallery) of every processed image.

Biomarkers use the best pre-trained regressor **per task** (selected in
``src/regression/fit_regressors.py`` — PCR for thickness, Quantile for echogenicity on
the current data).  All model-loading / inference / feature code is reused
from ``src/segmentation/inference.py`` — nothing is duplicated here.

Run:
    uv run streamlit run src/app.py
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
from typing import Any, cast

# Silence libtiff "Software tag" warnings from the ultrasound TIFFs. Must be
# set before cv2 is imported; setLogLevel is a fallback (absent in some builds).
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
import cv2

try:
    cv2.setLogLevel(0)  # ty: ignore[unresolved-attribute]
except AttributeError:
    pass
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig, OmegaConf
import pandas as pd
import streamlit as st

from src.segmentation.inference import (
    extract_features,
    infer_folder,
    load_regressor_bundle,
    load_seg_model,
    predict_biomarker,
)

# ── Paths / config (relative to repo root — the Streamlit CWD) ─────────
ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_CFG = ROOT / "conf" / "checkpoints" / "default.yaml"
POSTPROC_CFG = ROOT / "conf" / "postprocessing" / "default_postprocessing.yaml"
DATASET_CFG = ROOT / "conf" / "dataset" / "ultrassompele.yaml"
REGRESSORS_DIR = ROOT / "models" / "regression"
CACHE_DIR = ROOT / "outputs" / "app_cache"

_EPI_COLOR = (255, 90, 30)  # orange-red — epidermis
_SLEB_COLOR = (30, 120, 255)  # blue       — SLEB
_IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")

# Friendly labels for the persisted regressor keys.
_MODEL_LABELS = {
    "linear": "Linear",
    "pcr": "PCR",
    "quantile_50": "Quantile (q=0.5)",
    "ridge": "Ridge",
}


def _reg_label(bundle: dict) -> str:
    name = bundle.get("model_name", "?")
    return str(_MODEL_LABELS.get(name, name))


# Staged-image format tag: bump to invalidate old cache dirs when the
# staging changes. The dataset loads images as 3-channel colour
# (cv2.imread default), and the models were trained that way, so we MUST
# preserve all channels — collapsing to grayscale makes the model predict
# nothing.
_STAGE_VERSION = "rgb"


# ── Cached resources ───────────────────────────────────────────────────


@st.cache_resource(show_spinner=False)
def get_checkpoints() -> dict:
    return cast(
        "dict[str, Any]",
        OmegaConf.to_container(OmegaConf.load(CHECKPOINTS_CFG), resolve=True),
    )


@st.cache_resource(show_spinner=False)
def get_pipeline() -> list:
    cfg = cast("DictConfig", OmegaConf.load(POSTPROC_CFG))
    pipeline = OmegaConf.to_container(cfg.get("pipeline", []), resolve=True)
    return cast("list[Any]", pipeline or [])


@st.cache_resource(show_spinner="Loading segmentation model…")
def get_seg_model(checkpoint: str):
    return load_seg_model(checkpoint)


@st.cache_resource(show_spinner=False)
def get_bundles() -> dict:
    bundles = {}
    for name in ("thickness", "echogenicity"):
        p = REGRESSORS_DIR / f"{name}.joblib"
        if p.exists():
            bundles[name] = load_regressor_bundle(p)
    return bundles


@st.cache_resource(show_spinner=False)
def get_reference():
    """Ground-truth lookup for known dataset images.

    Returns ``(gt_df, target_cols, id_of)`` where ``gt_df`` is indexed by
    patient id, ``target_cols`` maps each experiment to its ground-truth
    column, and ``id_of`` extracts a patient id from a (de-prefixed) stem.
    Returns ``(None, {}, None)`` when the dataset table isn't available
    (e.g. arbitrary uploads with no ground truth).
    """
    try:
        from src.regression.measure import load_ground_truth
        from src.regression.regression_utils import make_id_extractor

        ds = cast("DictConfig", OmegaConf.load(DATASET_CFG))
        gt = load_ground_truth(ds)
        experiments = cast(
            "dict[str, Any]",
            OmegaConf.to_container(ds.experiments, resolve=True),
        )
        target_cols = {k: v["target_column"] for k, v in experiments.items()}
        return gt, target_cols, make_id_extractor(ds.id_pattern)
    except Exception as exc:  # noqa: BLE001
        import loguru

        loguru.logger.warning(f"No ground truth available: {exc}")
        return None, {}, None


def real_value(uid: str, experiment: str) -> float:
    """Ground-truth value for *experiment* of image *uid*, or NaN."""
    gt, target_cols, id_of = get_reference()
    if gt is None or id_of is None or experiment not in target_cols:
        return float("nan")
    pid = id_of(re.sub(r"^\d+_", "", uid))  # drop the staging index prefix
    if pid not in gt.index:
        return float("nan")
    try:
        return float(gt.loc[pid, target_cols[experiment]])
    except (KeyError, TypeError, ValueError):
        return float("nan")


# ── Image staging (any format → sort-safe grayscale .tif) ──────────────


def _sig(items: list[bytes]) -> str:
    h = hashlib.sha256()
    for b in items:
        h.update(b)
        h.update(b"|")
    return h.hexdigest()[:16]


def stage_uploads(files) -> tuple[Path, str]:
    """Stage uploaded files as 3-channel .tif into a signature-named dir."""
    blobs = [(f.name, f.getvalue()) for f in files]
    sig = _sig([b for _, b in blobs])
    workdir = CACHE_DIR / f"upload_{_STAGE_VERSION}_{sig}"
    _stage_tifs(blobs, workdir)
    return workdir, sig


def stage_folder(folder: str) -> tuple[Path, str]:
    """Convert every image in *folder* to a staged grayscale .tif dir."""
    src = Path(folder)
    paths = sorted(
        p
        for p in src.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )
    if not paths:
        raise FileNotFoundError(f"No images found in {folder}")
    blobs = [(p.name, p.read_bytes()) for p in paths]
    sig = hashlib.sha256(
        (str(src.resolve()) + "|" + _sig([b for _, b in blobs])).encode()
    ).hexdigest()[:16]
    workdir = CACHE_DIR / f"folder_{_STAGE_VERSION}_{sig}"
    _stage_tifs(blobs, workdir)
    return workdir, sig


def _stage_tifs(blobs: list[tuple[str, bytes]], workdir: Path) -> None:
    """Decode each image to 3-channel .tif — matching how the dataset loads.

    The dataset reads images with ``cv2.imread`` (default = 3-channel colour)
    and the models were trained that way, so we decode with ``IMREAD_COLOR``.
    Collapsing to grayscale here would starve the model of the channels it
    relies on and produce empty predictions.
    """
    if workdir.exists() and any(workdir.glob("*.tif")):
        return  # already staged (cache hit)
    workdir.mkdir(parents=True, exist_ok=True)
    for i, (name, data) in enumerate(blobs):
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            continue
        stem = re.sub(r"[^0-9A-Za-z]+", "_", Path(name).stem).strip("_")
        # Prefix with a numeric index so the dataset's int() sort key holds.
        cv2.imwrite(str(workdir / f"{i:03d}_{stem}.tif"), arr)


# ── Inference + biomarkers (cached by inputs) ──────────────────────────


@st.cache_data(show_spinner="Running segmentation + regression…")
def run_inference(checkpoint: str, workdir: str, sig: str) -> dict:
    """Segment every staged image and compute both biomarkers per image."""
    seg = get_seg_model(checkpoint)
    bundles = get_bundles()
    result = infer_folder(
        seg,
        base_path=workdir,
        pipeline_cfg=get_pipeline(),
        batch_size=8,
        num_workers=0,
    )

    records = []
    for i, uid in enumerate(result.uids):
        mask = result.pp[i].numpy().astype(np.uint8)
        raw = cv2.imread(
            str(Path(workdir) / f"{uid}.tif"), cv2.IMREAD_GRAYSCALE
        )
        if raw is None:
            continue
        gray = cv2.resize(
            raw,
            (mask.shape[1], mask.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        rec: dict[str, Any] = {"uid": uid, "mask": mask, "gray": gray}
        for name, b in bundles.items():
            layer_id = int(b["classes"][b["layer"]])
            feats = extract_features(
                mask,
                gray,
                b["feature_set"],
                layer_id,
                b["classes"],
                b["layer"],
            )
            rec[name] = predict_biomarker(feats, b)
            rec[f"{name}_unit"] = b["unit"]
        records.append(rec)
    return {"records": records, "n_classes": seg.n_classes}


# ── Geometry helpers for the annotations ───────────────────────────────


def thickness_column(mask: np.ndarray, epi_id: int) -> int | None:
    """Representative epidermis column: height closest to the layer mean.

    Heights are integer pixel counts, so when the layer is fairly uniform
    many columns tie for "closest to the mean". A plain argmin would return
    the left-most of them and snap the line to the image edge; instead we
    break ties toward the horizontal centre of the layer, so the line sits
    in the middle of the band.
    """
    heights = (mask == epi_id).sum(axis=0)
    nz = np.where(heights > 0)[0]
    if len(nz) == 0:
        return None
    mean_h = float(heights[nz].mean())
    dev = np.abs(heights[nz].astype(float) - mean_h)
    tied = nz[dev <= dev.min() + 1e-9]
    center = 0.5 * (float(nz.min()) + float(nz.max()))
    return int(tied[np.argmin(np.abs(tied - center))])


def epidermis_patch(
    mask: np.ndarray, epi_id: int, max_size: int = 40
) -> tuple[int, int, int] | None:
    """Largest square fully inside the epidermis (via distance transform)."""
    binary = (mask == epi_id).astype(np.uint8)
    if binary.sum() == 0:
        return None
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    _, maxv, _, (cx, cy) = cv2.minMaxLoc(dist)
    side = int(min(max_size, max(6, 2 * int(maxv))))
    h, w = mask.shape
    x0 = int(np.clip(cx - side // 2, 0, w - side))
    y0 = int(np.clip(cy - side // 2, 0, h - side))
    return x0, y0, side


def _overlay(
    gray: np.ndarray, mask: np.ndarray, epi_id: int, sleb_id: int | None
):
    """RGBA overlay of the layers over the grayscale image."""
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=float)
    if sleb_id is not None:
        rgba[mask == sleb_id] = [*[c / 255 for c in _SLEB_COLOR], 0.45]
    rgba[mask == epi_id] = [*[c / 255 for c in _EPI_COLOR], 0.55]
    return rgba


# ── Figure builders ────────────────────────────────────────────────────


def annotated_axes(ax, rec: dict, classes: dict) -> None:
    """Draw the prediction + thickness line + echogenicity zoom on *ax*."""
    gray, mask = rec["gray"], rec["mask"]
    epi_id = int(classes["epidermis"])
    sleb_id = classes.get("sleb")

    ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
    ax.imshow(_overlay(gray, mask, epi_id, sleb_id))
    ax.axis("off")

    col = thickness_column(mask, epi_id)
    if col is not None and "thickness" in rec:
        # Caliper bracket spanning ONLY the epidermis at this column, so its
        # length is the measured thickness; label sits beside it at mid-height.
        rows = np.where(mask[:, col] == epi_id)[0]
        y_top, y_bot = int(rows.min()), int(rows.max())
        mid_y = 0.5 * (y_top + y_bot)
        cap = max(2, mask.shape[1] // 60)
        ax.plot(
            [col, col],
            [y_top, y_bot],
            color="#FFD400",
            lw=1.8,
            solid_capstyle="butt",
            zorder=6,
        )
        ax.plot(
            [col, col + cap], [y_top, y_top], color="#FFD400", lw=1.8, zorder=6
        )
        ax.plot(
            [col, col + cap], [y_bot, y_bot], color="#FFD400", lw=1.8, zorder=6
        )
        ax.text(
            col + cap + 3,
            mid_y,
            f"{rec['thickness']:.1f} {rec.get('thickness_unit', 'μm')}",
            color="#FFD400",
            fontsize=8,
            fontweight="bold",
            va="center",
            ha="left",
            clip_on=False,
            bbox=dict(
                boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.6
            ),
            zorder=7,
        )

    patch = epidermis_patch(mask, epi_id)
    if patch is not None and "echogenicity" in rec:
        x0, y0, side = patch
        axins = ax.inset_axes([0.58, 0.02, 0.40, 0.40])
        axins.imshow(gray, cmap="gray", vmin=0, vmax=255)
        axins.imshow(_overlay(gray, mask, epi_id, sleb_id))
        axins.set_xlim(x0, x0 + side)
        axins.set_ylim(y0 + side, y0)
        axins.set_xticks([])
        axins.set_yticks([])
        for s in axins.spines.values():
            s.set_edgecolor("#FFD400")
            s.set_linewidth(1.4)
        axins.set_title(
            f"Echo {rec['echogenicity']:.1f} {rec.get('echogenicity_unit', 'a.u.')}",
            fontsize=7.5,
            color="#FFD400",
            fontweight="bold",
            pad=4,
            bbox=dict(
                boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.65
            ),
        )
        ax.indicate_inset_zoom(axins, edgecolor="#FFD400", alpha=0.9)


def side_by_side(rec: dict, classes: dict):
    fig, (a_raw, a_pred) = plt.subplots(1, 2, figsize=(9, 4.6))
    a_raw.imshow(rec["gray"], cmap="gray", vmin=0, vmax=255)
    a_raw.set_title("Raw image")
    a_raw.axis("off")
    annotated_axes(a_pred, rec, classes)
    a_pred.set_title("Prediction + biomarkers")
    fig.suptitle(rec["uid"], fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def thumbnail(rec: dict, classes: dict):
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    annotated_axes(ax, rec, classes)
    fig.tight_layout(pad=0.2)
    return fig


# ── Page ────────────────────────────────────────────────────────────────


def main() -> None:
    st.set_page_config(
        page_title="Skin US — Segmentation & Biomarkers", layout="wide"
    )
    st.title("Skin Ultrasound — Segmentation & Biomarker Estimation")

    checkpoints = get_checkpoints()
    bundles = get_bundles()
    if not bundles:
        st.error(
            "No regressor bundles found in models/regression/. Run:\n\n"
            "`uv run src/regression/fit_regressors.py "
            "dataset.predictions_dir=outputs/<best_run>/predictions/postprocessed`"
        )
        return
    classes = next(iter(bundles.values()))["classes"]

    # ── Sidebar controls ──────────────────────────────────────────────
    with st.sidebar:
        st.header("Settings")
        model_key = st.radio(
            "Segmentation model",
            list(checkpoints),
            format_func=lambda k: checkpoints[k]["label"],
        )
        mode = st.radio("Input", ["Upload images", "Folder path"])
        files = folder = None
        if mode == "Upload images":
            files = st.file_uploader(
                "Images",
                type=[e[1:] for e in _IMAGE_EXTS],
                accept_multiple_files=True,
            )
        else:
            folder = st.text_input("Folder path", value="data/ultrassompele")
        run = st.button("Run predictions", type="primary")
        reg_txt = " · ".join(
            f"{b['display_name']}: **{_reg_label(b)}**"
            for b in bundles.values()
        )
        st.caption(f"Pre-trained regressors (best per task) — {reg_txt}")

    checkpoint = checkpoints[model_key]["checkpoint"]
    if not Path(checkpoint).exists():
        st.error(f"Checkpoint not found: {checkpoint}")
        return

    # ── Trigger inference ─────────────────────────────────────────────
    if run:
        try:
            if mode == "Upload images":
                if not files:
                    st.warning("Upload at least one image.")
                    st.stop()
                workdir, sig = stage_uploads(files)
            else:
                if not folder:
                    st.warning("Enter a folder path with images.")
                    st.stop()
                workdir, sig = stage_folder(folder)
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()
        st.session_state["out"] = run_inference(checkpoint, str(workdir), sig)
        st.session_state["model_key"] = model_key
        st.session_state.pop("thumbs", None)

    out = st.session_state.get("out")
    if out is None:
        st.info("Choose a model and images, then press **Run predictions**.")
        return

    records = out["records"]
    st.success(
        f"{len(records)} image(s) · model: "
        f"{checkpoints[st.session_state['model_key']]['label']}"
    )

    # ── Summary table: predicted vs. real (+ difference) per biomarker ─
    unit_t = records[0].get("thickness_unit", "μm")
    unit_e = records[0].get("echogenicity_unit", "a.u.")

    def _row(r: dict) -> dict:
        row: dict = {"image": r["uid"]}
        for exp, unit in (("thickness", unit_t), ("echogenicity", unit_e)):
            pred = float(r.get(exp, float("nan")))
            real = real_value(r["uid"], exp)
            row[f"Predicted {exp} ({unit})"] = round(pred, 1)
            row[f"Real {exp} ({unit})"] = round(real, 1)
            row[f"Δ {exp} ({unit})"] = round(pred - real, 1)
        return row

    table = pd.DataFrame([_row(r) for r in records])
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption(
        "Δ = predicted − real. Real values appear only for known dataset "
        "images (matched by patient id); blank for unrecognised uploads."
    )

    # ── Detailed view ─────────────────────────────────────────────────
    st.subheader("Detailed view")
    uids = [r["uid"] for r in records]
    pick = st.selectbox("Image", uids)
    rec = records[uids.index(pick)]
    fig = side_by_side(rec, classes)
    st.pyplot(fig)
    plt.close(fig)

    # ── Library / gallery (paginated, thumbnails cached in session) ────
    st.subheader("Library")
    per_page = 12
    n_pages = (len(records) + per_page - 1) // per_page
    page = (
        st.number_input(f"Page (1–{n_pages})", 1, max(n_pages, 1), 1)
        if n_pages > 1
        else 1
    )
    thumbs = st.session_state.setdefault("thumbs", {})

    start = (int(page) - 1) * per_page
    shown = records[start : start + per_page]
    cols = st.columns(4)
    for j, rec in enumerate(shown):
        if rec["uid"] not in thumbs:
            f = thumbnail(rec, classes)
            import io

            buf = io.BytesIO()
            f.savefig(buf, format="png", dpi=90, bbox_inches="tight")
            plt.close(f)
            thumbs[rec["uid"]] = buf.getvalue()
        with cols[j % 4]:
            st.image(
                thumbs[rec["uid"]],
                caption=(
                    f"{rec['uid']} · {rec.get('thickness', 0):.1f} {unit_t} · "
                    f"{rec.get('echogenicity', 0):.1f} {unit_e}"
                ),
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
