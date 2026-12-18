"""Read a Medical Event Data Standard (MEDS) dataset and audit a prediction task on it.

A MEDS dataset is a folder with ``data/`` (Parquet shards of events,
usually in ``train/``, ``tuning/`` and ``held_out/`` sub-folders) and
``metadata/`` (``subject_splits.parquet``, ``codes.parquet``,
``dataset.json``). A task is a folder or file of labels with ``subject_id``,
``prediction_time`` and a value column.

MEDS records one time per event. Whether that time is the clinical or the
storage time depends on the extraction pipeline, so availability is marked
``assumed`` for every timed event; static rows (null time) are marked
``record_start``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._time import as_datetime

PathLike = Union[str, Path]
LABEL_VALUE_COLUMNS = ("boolean_value", "integer_value", "float_value", "categorical_value")


def _parquet_files(folder: Path) -> List[Path]:
    if folder.is_file():
        return [folder]
    return sorted(p for p in folder.rglob("*.parquet") if p.is_file())


def _require_parquet() -> None:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        try:
            import fastparquet  # noqa: F401
        except ImportError as exc:
            raise ImportError("MEDS datasets are Parquet files; install pyarrow with "
                              "pip install \"icu-leakage-check[fast]\"") from exc


def read_meds_data(
    root: PathLike,
    subjects: Optional[Iterable] = None,
    columns: Optional[Sequence[str]] = None,
    max_shards: Optional[int] = None,
) -> pd.DataFrame:
    """Read event shards under ``root/data`` (or ``root`` itself), with a ``shard_split`` column.

    ``shard_split`` is the name of the sub-folder a shard came from
    (``train``, ``tuning``, ``held_out``) when the dataset is laid out that way.
    """
    _require_parquet()
    root = Path(root)
    data_dir = root / "data" if (root / "data").is_dir() else root
    files = _parquet_files(data_dir)
    if max_shards:
        files = files[:max_shards]
    if not files:
        raise FileNotFoundError(f"No Parquet shards under {data_dir}")
    want = set(subjects) if subjects is not None else None
    frames = []
    for f in files:
        d = pd.read_parquet(f, columns=list(columns) if columns else None)
        if want is not None:
            d = d[d["subject_id"].isin(want)]
        rel = f.relative_to(data_dir).parts
        d["shard_split"] = rel[0] if len(rel) > 1 else None
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def read_meds_splits(root: PathLike) -> pd.DataFrame:
    """``subject_id`` and ``split`` from ``metadata/subject_splits.parquet``."""
    p = Path(root) / "metadata" / "subject_splits.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found")
    return pd.read_parquet(p)


def read_meds_labels(path: PathLike) -> pd.DataFrame:
    """Read a MEDS label file or folder; adds ``label`` from the first non-empty value column."""
    p = Path(path)
    files = _parquet_files(p) if p.is_dir() else [p]
    if not files:
        raise FileNotFoundError(f"No label files under {p}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    for c in ("subject_id", "prediction_time"):
        if c not in df.columns:
            raise KeyError(f"MEDS labels need a {c!r} column")
    df["prediction_time"] = as_datetime(df["prediction_time"])
    for c in LABEL_VALUE_COLUMNS:
        if c in df.columns and df[c].notna().any():
            df["label"] = df[c].astype(float) if c != "categorical_value" else df[c]
            break
    return df


def events_from_meds(df: pd.DataFrame, value: str = "numeric") -> pd.DataFrame:
    """Canonical two-clock events from MEDS rows (entity is ``subject_id``).

    ``value="numeric"`` uses ``numeric_value`` and falls back to 1.0 (code
    present); ``"text"`` falls back to ``text_value`` before 1.0.
    """
    t = as_datetime(df["time"])
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert("UTC").dt.tz_localize(None)
    v = pd.to_numeric(df["numeric_value"], errors="coerce") if "numeric_value" in df.columns else pd.Series(np.nan, index=df.index)
    if value == "text" and "text_value" in df.columns:
        v = v.where(v.notna(), df["text_value"])
    v = v.where(v.notna(), 1.0)
    out = pd.DataFrame({
        "entity_id": df["subject_id"].values,
        "variable": df["code"].astype(str).values,
        "value": v.values,
        "event_time": t.values,
        "available_time": t.values,
        "end_time": pd.Series(pd.NaT, index=df.index).values,
        "source": "data." + df["code"].astype(str).str.split("//").str[0],
        "hindsight": False,
        "availability_basis": np.where(t.isna(), "record_start", "assumed"),
    })
    return out


def instances_from_labels(labels: pd.DataFrame, splits: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per prediction instance: ``instance_id``, ``subject_id``, ``index_time``, ``label`` and ``split``."""
    inst = labels.copy().reset_index(drop=True)
    inst["index_time"] = as_datetime(inst["prediction_time"])
    inst["instance_id"] = inst["subject_id"].astype(str) + "@" + inst["index_time"].astype(str)
    if splits is not None and "split" not in inst.columns:
        inst = inst.merge(splits[["subject_id", "split"]], on="subject_id", how="left")
    return inst


def expand_events_to_instances(events: pd.DataFrame, instances: pd.DataFrame) -> pd.DataFrame:
    """Re-key subject events to prediction instances (one copy per instance of the subject)."""
    m = events.merge(instances[["subject_id", "instance_id"]], left_on="entity_id", right_on="subject_id", how="inner")
    m["entity_id"] = m["instance_id"]
    return m.drop(columns=["subject_id", "instance_id"])


def meds_task_table(
    data: pd.DataFrame,
    labels: pd.DataFrame,
    splits: Optional[pd.DataFrame] = None,
    window_hours: Optional[float] = None,
    top_codes: int = 50,
    aggregations: Sequence[str] = ("count", "last"),
    include_static: bool = True,
):
    """Build a reference feature table for a MEDS task, with provenance, ready to audit.

    The table uses the ``top_codes`` most frequent codes before the
    prediction times, aggregated over ``window_hours`` (all history when
    ``None``), with data up to and including each prediction time as the MEDS
    label convention allows. It is a reference featurisation for auditing the
    task definition and splits, not a model.

    Returns ``(table, provenance)`` where ``table`` has ``instance_id``,
    ``subject_id``, ``index_time``, ``label``, ``split`` and the features.
    """
    from ..features import build_window_features

    ev = events_from_meds(data)
    if not include_static:
        ev = ev[ev["availability_basis"] != "record_start"]
    inst = instances_from_labels(labels, splits)
    ev_i = expand_events_to_instances(ev, inst.rename(columns={})[["subject_id", "instance_id"]])
    idx = inst[["instance_id", "index_time"]].rename(columns={"instance_id": "entity_id"})
    before = ev_i.merge(idx, on="entity_id")
    before = before[before["event_time"].isna() | (before["event_time"] <= before["index_time"])]
    codes = before["variable"].value_counts().head(top_codes).index.tolist()
    static = ev_i["availability_basis"] == "record_start"
    if include_static:
        # static rows have no time: give them the earliest representable time so window filters keep them
        ev_i = ev_i.copy()
        ev_i.loc[static, "event_time"] = pd.Timestamp("1900-01-01")
        ev_i.loc[static, "available_time"] = pd.Timestamp("1900-01-01")
    feats, prov = build_window_features(ev_i, idx, window=window_hours, aggregations=aggregations,
                                        variables=codes, return_provenance=True)
    if include_static:
        prov.loc[prov["availability_basis"] == "record_start", ["event_time", "available_time"]] = pd.NaT
    table = inst.merge(feats, left_on="instance_id", right_index=True, how="left")
    return table, prov
