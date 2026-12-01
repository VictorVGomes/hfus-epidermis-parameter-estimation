"""Extract TensorBoard scalar curves to CSV for a configured set of runs.

Every scalar tag logged by each run is written to
``<csv_dir>/<run_key>__<tag>.csv`` with ``step,value`` columns, ready for
``src/reporting/plot_curves.py``.  The run set and output directory come from
``conf/reporting/curves`` — nothing is hardcoded.

Usage:
    uv run src/reporting/extract_curves.py
    uv run src/reporting/extract_curves.py curves.csv_dir=outputs/my_curves
"""

from __future__ import annotations

import csv
from pathlib import Path

import hydra
from loguru import logger
from omegaconf import DictConfig
from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)


@hydra.main(
    config_path="../../conf", config_name="extract_curves", version_base=None
)
def main(cfg: DictConfig) -> None:
    csv_dir = Path(cfg.curves.csv_dir)
    csv_dir.mkdir(parents=True, exist_ok=True)

    for run_key, run in cfg.curves.runs.items():
        log_path = Path(run.log_dir)
        if not log_path.exists():
            logger.warning(
                f"[{run_key}] log dir not found: {log_path} — skipping"
            )
            continue

        ea = EventAccumulator(str(log_path))
        ea.Reload()
        tags = sorted(ea.Tags()["scalars"])
        logger.info(f"[{run_key}] {len(tags)} scalar tags in {log_path}")

        for tag in tags:
            events = ea.Scalars(tag)
            safe_tag = tag.replace("/", "_").replace(" ", "_")
            out_csv = csv_dir / f"{run_key}__{safe_tag}.csv"
            with open(out_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["step", "value"])
                for e in events:
                    writer.writerow([e.step, e.value])
            logger.debug(f"  wrote {out_csv.name} ({len(events)} steps)")

    logger.success(f"Extracted curves → {csv_dir}")


if __name__ == "__main__":
    main()
