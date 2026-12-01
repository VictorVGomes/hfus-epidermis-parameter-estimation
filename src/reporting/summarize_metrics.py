"""Summarize best-checkpoint metrics across a configured set of runs.

For every run in ``conf/reporting/metrics`` it locates the epoch where the
``monitor`` scalar is best (``mode`` = min/max) and reports each
``metrics_of_interest`` value at that same step.  Works for any set of
TensorBoard runs; nothing is architecture-specific.

Usage:
    uv run src/reporting/summarize_metrics.py
    uv run src/reporting/summarize_metrics.py metrics.monitor=val/f1 metrics.mode=max
"""

from __future__ import annotations

from pathlib import Path

import hydra
from loguru import logger
from omegaconf import DictConfig
from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)


@hydra.main(
    config_path="../../conf",
    config_name="summarize_metrics",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    monitor = cfg.metrics.monitor
    mode = cfg.metrics.mode
    pick = min if mode == "min" else max
    interest = list(cfg.metrics.metrics_of_interest)

    for run_key, run in cfg.metrics.runs.items():
        log_path = Path(run.log_dir)
        label = run.get("label", run_key)
        notes = run.get("notes", "")

        if not log_path.exists():
            logger.warning(f"[{run_key}] log dir not found: {log_path}")
            continue

        ea = EventAccumulator(str(log_path))
        ea.Reload()
        tags = ea.Tags()["scalars"]

        if monitor not in tags:
            logger.warning(f"[{run_key}] '{monitor}' not logged — skipping")
            continue

        best = pick(ea.Scalars(monitor), key=lambda e: e.value)
        print(f"\n{'=' * 60}")
        print(f"{run_key} | {label}")
        if notes:
            print(f"  Notes    : {notes}")
        print(f"  Best step: {best.step}  |  {monitor}: {best.value:.4f}")

        for tag in interest:
            if tag == monitor or tag not in tags:
                if tag not in tags:
                    print(f"  {tag}: not logged")
                continue
            at_best = [e.value for e in ea.Scalars(tag) if e.step == best.step]
            if at_best:
                print(f"  {tag} @ best step: {at_best[0]:.4f}")
            else:
                own = pick(ea.Scalars(tag), key=lambda e: e.value)
                print(f"  {tag} (own best, diff step): {own.value:.4f}")


if __name__ == "__main__":
    main()
