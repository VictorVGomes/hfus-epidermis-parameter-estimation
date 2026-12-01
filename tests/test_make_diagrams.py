"""Tests for src/reporting/make_diagrams.py (rendering + config-driven labels)."""

from __future__ import annotations

from pathlib import Path

from src.reporting.make_diagrams import (
    _HH,
    _format_pp_step,
    _ramp,
    main,
)

from ._helpers import compose_cfg


def test_ramp_exact_interpolate_and_degenerate() -> None:
    assert _ramp(224, _HH, [112, 224], 1.8, 7.5) == 7.5  # exact hit
    mid = _ramp(150, _HH, [112, 224], 1.8, 7.5)  # interpolated
    assert 1.8 < mid < 7.5
    assert _ramp(50, _HH, [50], 1.8, 7.5) == (1.8 + 7.5) / 2  # single value


def test_format_pp_step_variants() -> None:
    cca = _format_pp_step(
        "ConnectedComponentAnalysis", {"min_size": 50, "connectivity": 1}
    )
    assert "Connected Component Analysis" in cca
    assert "min_size = 50 px" in cca and "4-connected" in cca

    morph = _format_pp_step(
        "MorphologicalOperations",
        {"operation": "closing", "kernel_size": 3, "iterations": 1},
    )
    assert "Morphological Closing" in morph
    assert "3×3 kernel" in morph and "1 iteration" in morph

    assert _format_pp_step("HoleFilling", None) == "Hole Filling"


def test_main_renders_all_diagrams(tmp_path: Path) -> None:
    out = tmp_path / "diagrams"
    cfg = compose_cfg(
        "make_diagrams", overrides={"diagrams.output_dir": str(out)}
    )
    main.__wrapped__(cfg)

    for stem in (
        "1_preprocessing_pipeline",
        "2_model_architecture",
        "3_postprocessing_pipeline",
    ):
        assert (out / f"{stem}.png").exists()
        assert (out / f"{stem}.pdf").exists()
