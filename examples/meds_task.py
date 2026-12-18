"""Audit a prediction task defined on a MEDS dataset.

MEDS (Medical Event Data Standard) is the common format produced by the MIMIC-IV, eICU, AUMCdb, HiRID,
SICdb and other ETLs of the MEDS project. A task is a set of labels with ``subject_id``,
``prediction_time`` and a value. This script audits a task's splits and timing with a reference
featurisation. Without ``--root`` it writes and audits a small simulated MEDS dataset.

    python meds_task.py --out meds_audit
    python meds_task.py --root /data/MIMIC-IV_MEDS --labels /data/MIMIC-IV_MEDS/labels/mortality_24h --out meds_audit

MEDS keeps one time per event, so whether it is the clinical or the storage time depends on the ETL.
The audit therefore marks the availability of every timed event as assumed, and passes of the timing
checks are reported as partially verified. If your ETL records the storage time, rebuild the events
with that clock and use ``icu_leakage_check.events.assign_availability``.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from icu_leakage_check import audit
from icu_leakage_check.adapters import meds_task_table, read_meds_data, read_meds_labels, read_meds_splits


def write_simulated_meds(root: Path, n: int = 300, seed: int = 0) -> Path:
    """A tiny MEDS dataset: static sex, hourly lactate and heart rate, a 24 h mortality task."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2150-01-01")
    rows, labels = [], []
    for s in range(n):
        sev = rng.normal()
        died = rng.random() < 1 / (1 + np.exp(-(-2.0 + 1.2 * sev)))
        rows.append({"subject_id": s, "time": pd.NaT, "code": str(rng.choice(["SEX//F", "SEX//M"])), "numeric_value": np.nan})
        for h in np.sort(rng.uniform(0, 96, 20)):
            rows.append({"subject_id": s, "time": t0 + pd.Timedelta(seconds=round(float(h) * 3600)), "code": "LAB//lactate",
                         "numeric_value": float(np.exp(0.3 + 0.3 * sev + rng.normal(0, 0.2)))})
            rows.append({"subject_id": s, "time": t0 + pd.Timedelta(seconds=round(float(h) * 3600)), "code": "VITAL//heart_rate",
                         "numeric_value": float(85 + 8 * sev + rng.normal(0, 6))})
        labels.append({"subject_id": s, "prediction_time": t0 + pd.Timedelta(hours=24), "boolean_value": bool(died)})
    data = pd.DataFrame(rows)
    split = {s: ("train" if s < 0.8 * n else "tuning" if s < 0.9 * n else "held_out") for s in range(n)}
    for sp in ("train", "tuning", "held_out"):
        (root / "data" / sp).mkdir(parents=True, exist_ok=True)
        data[data["subject_id"].map(split) == sp].to_parquet(root / "data" / sp / "0.parquet", index=False)
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"subject_id": list(split), "split": list(split.values())}).to_parquet(root / "metadata" / "subject_splits.parquet")
    (root / "labels" / "mortality_24h").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(labels).to_parquet(root / "labels" / "mortality_24h" / "0.parquet")
    return root / "labels" / "mortality_24h"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", help="MEDS dataset folder (with data/ and metadata/)")
    ap.add_argument("--labels", help="Task labels: a Parquet file or a folder of them")
    ap.add_argument("--window-hours", type=float, default=24.0)
    ap.add_argument("--out", default="meds_audit")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    root = Path(args.root) if args.root else out / "simulated_meds"
    labels_path = Path(args.labels) if args.labels else None
    if not args.root:
        labels_path = write_simulated_meds(root)
    if labels_path is None:
        ap.error("--labels is required with --root")

    data = read_meds_data(root)
    labels = read_meds_labels(labels_path)
    table, prov = meds_task_table(data, labels, read_meds_splits(root), window_hours=args.window_hours)
    features = [c for c in table.columns if "__" in c]
    result = audit(table, "label", "split", dataset="meds", patient_id="subject_id", stay_id="instance_id",
                   index_time="index_time", feature_columns=features, events=prov, split_strategy="patient")
    print(result.summary())
    print()
    print(result.type_coverage().to_string(index=False))
    result.to_html(str(out / "meds_task_report.html"))
    result.to_card(str(out / "meds_task_card.md"), title="Audit card: MEDS task")
    print(f"\nReport and card written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
