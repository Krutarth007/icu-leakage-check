"""Convert source tables into a common long event format with two clocks.

Every event row carries the columns below. Times are pandas datetimes for
datetime sources and numeric minutes for offset sources (offsets in seconds,
milliseconds or hours are converted to minutes); a single event frame should
use one representation throughout.

=====================  ========================================================
``entity_id``          unit of prediction the event belongs to (stay, admission ...)
``variable``           what was measured or done (item id, lab name, vital name ...)
``value``              recorded value (numeric where possible)
``event_time``         clinical time of the event (first clock)
``available_time``     earliest time the value was available (second clock)
``end_time``           end of an interval event, otherwise missing
``source``             ``table.column`` the value came from
``hindsight``          True when the source column is only known in hindsight
``availability_basis`` how ``available_time`` was obtained (see below)
=====================  ========================================================

``availability_basis`` records the evidence behind each availability time, so
an audit can say how much of a pass was verified:

``recorded``
    the source has a separate storage, entry or issue time for the row.
``override``
    the analyst chose another column as the availability time.
``date_resolution``
    only a date is known; the value counts as available at the end of the day.
``fixed_delay``
    the clinical time plus a documented fixed delay (for example hourly aggregates).
``window_end``
    a summary of a fixed window, available when the window closes.
``encounter_end``
    an undated source, available at the end of the encounter.
``record_start``
    a descriptive field of a static table, known from the start of the record.
``assumed``
    no availability clock exists; availability is assumed equal to clinical time.
``missing``
    no usable time at all.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._time import as_datetime
from .schemas import DatasetSchema, get_schema
from .schemas.base import DATE_ONLY, DICTIONARY, FIRST_DAY, LINKED, STATIC, UNTIMED

EVENT_COLUMNS = [
    "entity_id",
    "variable",
    "value",
    "event_time",
    "available_time",
    "end_time",
    "source",
    "hindsight",
    "availability_basis",
]

#: Bases for which availability was not observed directly.
UNVERIFIED_BASES = ("assumed", "missing")


def _later(a: pd.Series, b: pd.Series) -> pd.Series:
    """Element-wise later of two time series, ignoring missing values."""
    out = a.copy()
    take_b = b.notna() & (a.isna() | (b > a))
    out[take_b] = b[take_b]
    return out


def to_minutes(values, dataset: Union[str, DatasetSchema]) -> pd.Series:
    """Convert numeric offsets of a dataset (seconds, milliseconds, hours) to minutes."""
    schema = get_schema(dataset)
    s = pd.to_numeric(pd.Series(values), errors="coerce")
    if schema is None or not schema.is_offset:
        return s
    return s * schema.minutes_per_unit


def _melt_columns(spec, data: pd.DataFrame, ent: str, var_col: Optional[str], value_columns) -> list:
    if value_columns is not None:
        return [c.lower() for c in value_columns]
    resolved_times = {spec.resolve(c, data.columns) for c in spec.time_columns()}
    skip = set(spec.id_columns) | set(spec.time_columns()) | resolved_times | set(spec.calendar_columns) | {ent}
    if var_col:
        skip.add(var_col)
    if spec.wide_value_columns == ("*",):
        return [c for c in data.columns if c not in skip]
    if spec.wide_value_columns:
        return [c for c in spec.wide_value_columns if c in data.columns]
    if spec.timing in (FIRST_DAY, STATIC):
        return [c for c in data.columns if c not in skip]
    if spec.value_column:
        v = spec.resolve(spec.value_column, data.columns)
        return [v] if v else []
    return []


def events_from_table(
    df: pd.DataFrame,
    table: str,
    dataset: Union[str, DatasetSchema],
    entity_column: Optional[str] = None,
    variable_column: Optional[str] = None,
    value_columns: Optional[Sequence[str]] = None,
    encounter_end: Optional[Mapping] = None,
    date_policy: str = "end_of_day",
    available_time: Optional[str] = None,
    event_time: Optional[str] = None,
) -> pd.DataFrame:
    """Turn a raw table into canonical two-clock events using the dataset registry.

    Parameters
    ----------
    df:
        Table as returned by :func:`icu_leakage_check.io.read_table` (any column case).
    table:
        Table name in the registry (for example ``"labevents"``, ``"lab"`` or ``"numericitems"``).
    entity_column:
        Column that identifies the prediction unit. Defaults to the table's
        natural entity. Join a stay identifier onto hospital-level tables first
        if you predict per ICU stay (see :func:`attach_entity`).
    variable_column, value_columns:
        Override the registry defaults. Several ``value_columns`` are melted
        into separate variables.
    encounter_end:
        Mapping from entity to the end of its encounter, in the same time
        representation as the events. Used as the availability time of undated
        sources and of hindsight columns of static tables; without it their
        availability is left missing, which the audit reports as undated.
    date_policy:
        ``"end_of_day"`` (default) treats date-only values as available at the
        end of that day, the conservative choice. ``"start_of_day"`` uses
        midnight and will usually leak same-day information.
    available_time:
        Use this column as the availability time instead of the registry's
        (for example ``"starttime"`` for MIMIC-IV infusion rates). Rows are then
        marked ``override`` so the choice is visible in every audit.
    event_time:
        Use this column as the clinical time instead of the registry's.
    """
    schema = get_schema(dataset)
    if schema is None:
        raise ValueError("events_from_table needs a dataset registry; see icu_leakage_check.schemas.list_datasets()")
    spec = schema.table(table)
    if spec.timing == DICTIONARY:
        raise ValueError(f"{spec.name} is a dictionary table and has no patient events")
    if date_policy not in ("end_of_day", "start_of_day"):
        raise ValueError("date_policy must be 'end_of_day' or 'start_of_day'")
    data = df.copy()
    data.columns = [str(c).lower() for c in data.columns]
    ent = spec.resolve(entity_column or spec.entity_column, data.columns)
    if ent is None:
        raise KeyError(
            f"Entity column {(entity_column or spec.entity_column)!r} not in table {spec.name}; "
            f"pass entity_column= (columns: {sorted(data.columns)[:20]})"
        )
    var_col = spec.resolve(variable_column or spec.variable_column, data.columns)
    vals = _melt_columns(spec, data, ent, var_col, value_columns)

    is_dt = schema.time_kind == "datetime"
    factor = schema.minutes_per_unit

    def col(name) -> pd.Series:
        real = spec.resolve(name, data.columns) if name else None
        if real is None:
            return pd.Series(pd.NaT if is_dt else np.nan, index=data.index)
        s = data[real]
        if is_dt:
            s = as_datetime(s)
            if getattr(s.dt, "tz", None) is not None:
                s = s.dt.tz_convert("UTC").dt.tz_localize(None)
            return s
        return pd.to_numeric(s, errors="coerce") * factor

    empty = pd.Series(pd.NaT if is_dt else np.nan, index=data.index)
    basis = pd.Series("missing", index=data.index, dtype=object)
    delay = spec.availability_delay_minutes or 0.0
    delay_td = pd.Timedelta(minutes=delay) if is_dt else delay

    if spec.timing == FIRST_DAY:
        fd = float(spec.first_day_minutes or schema.first_day_minutes)
        if is_dt:
            # Window boundaries depend on the stay start, which a first-day table does not carry.
            ev_t, av_t, end_t = empty.copy(), empty.copy(), empty.copy()
            basis[:] = "window_end"
        else:
            ev_t = pd.Series(0.0, index=data.index)
            av_t = pd.Series(fd, index=data.index)
            end_t = av_t.copy()
            basis[:] = "window_end"
    elif spec.timing in (UNTIMED, LINKED):
        ev_t, end_t = empty.copy(), empty.copy()
        if encounter_end is not None:
            av_t = data[ent].map(encounter_end)
            if is_dt:
                av_t = as_datetime(av_t)
            basis[av_t.notna()] = "encounter_end"
        else:
            av_t = empty.copy()
    else:
        ev_t = col(event_time or spec.event_time)
        from_fallback = pd.Series(False, index=data.index)
        if not event_time and spec.event_time_fallback:
            fb = col(spec.event_time_fallback)
            from_fallback = ev_t.isna() & fb.notna()
            ev_t = ev_t.fillna(fb)
        end_t = col(spec.end_time)
        if available_time:
            if spec.resolve(available_time, data.columns) is None:
                raise KeyError(f"available_time override {available_time!r} is not a column of {spec.name}")
            av_t = col(available_time)
            basis[av_t.notna()] = "override"
        else:
            av_t = col(spec.available_time)
            basis[av_t.notna()] = "recorded"
            if spec.available_time_fallback:
                fb = col(spec.available_time_fallback)
                use = av_t.isna() & fb.notna()
                if is_dt and spec.available_time_fallback.endswith("date"):
                    fb = fb.dt.normalize() + pd.Timedelta(days=1)
                av_t = av_t.where(~use, fb)
                basis[use] = "date_resolution" if spec.available_time_fallback.endswith("date") else "recorded"
        date_rows = pd.Series(spec.timing == DATE_ONLY, index=data.index)
        if is_dt and spec.event_time_fallback and spec.event_time_fallback.endswith("date"):
            date_rows |= from_fallback
        if is_dt and date_rows.any():
            ev_t = ev_t.where(~date_rows, ev_t.dt.normalize())
            day_end = ev_t + (pd.Timedelta(days=1) if date_policy == "end_of_day" else pd.Timedelta(0))
            no_clock = date_rows & (av_t.isna() | (basis == "date_resolution"))
            av_t = av_t.where(~no_clock, day_end)
            basis[no_clock & ev_t.notna()] = "date_resolution"
        assumed = av_t.isna() & ev_t.notna()
        if delay:
            av_t = av_t.where(~assumed, ev_t + delay_td)
            basis[assumed] = "fixed_delay"
        else:
            av_t = av_t.where(~assumed, ev_t)
            basis[assumed] = "record_start" if spec.timing == STATIC else "assumed"
        # availability can never precede the clinical time
        later = _later(ev_t, av_t)
        av_t = later.where(av_t.notna(), av_t)

    hindsight_cols = set(spec.hindsight_columns) | set(spec.outcome_columns)
    frames = []
    base = pd.DataFrame({
        "entity_id": data[ent].values,
        "event_time": ev_t.values,
        "available_time": av_t.values,
        "end_time": end_t.values,
        "availability_basis": basis.values,
    })
    if not vals:
        f = base.copy()
        f["variable"] = data[var_col].astype(str).values if var_col else np.repeat(spec.name, len(data))
        f["value"] = 1.0
        f["source"] = spec.name
        f["hindsight"] = spec.timing == UNTIMED
        frames.append(f)
    else:
        for v in vals:
            if v not in data.columns:
                continue
            f = base.copy()
            raw = data[v]
            num = pd.to_numeric(raw, errors="coerce")
            f["value"] = num.where(num.notna() | raw.isna(), raw).values
            if var_col and len(vals) == 1 and spec.timing not in (FIRST_DAY, STATIC):
                f["variable"] = data[var_col].astype(str).values
            elif var_col and len(vals) > 1 and spec.timing not in (FIRST_DAY, STATIC):
                f["variable"] = (data[var_col].astype(str) + "__" + v).values
            else:
                f["variable"] = v
            f["source"] = f"{spec.name}.{v}"
            f["hindsight"] = (v in hindsight_cols) or spec.timing == UNTIMED
            if spec.timing == STATIC and v in hindsight_cols:
                if encounter_end is not None:
                    end = data[ent].map(encounter_end)
                    f["available_time"] = (as_datetime(end) if is_dt else end).values
                    f["availability_basis"] = np.where(pd.Series(f["available_time"]).notna(), "encounter_end", "missing")
                else:
                    f["available_time"] = empty.values
                    f["availability_basis"] = "missing"
                f["event_time"] = empty.values
            frames.append(f)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=EVENT_COLUMNS)
    out = out.dropna(subset=["value"]) if len(out) else out
    return out[EVENT_COLUMNS].reset_index(drop=True)


def assign_availability(
    events: pd.DataFrame,
    mask,
    times,
    basis: str = "override",
) -> pd.DataFrame:
    """Set the availability time of selected events, for example billing rows to encounter end.

    ``mask`` is a boolean array or a function of the events frame; ``times`` is
    a scalar, an array aligned with ``events`` or a mapping from ``entity_id``
    to time. Availability never moves earlier than the clinical time.
    """
    ev = events.copy()
    m = mask(ev) if callable(mask) else np.asarray(mask, dtype=bool)
    m = pd.Series(m, index=ev.index)
    if isinstance(times, Mapping) or isinstance(times, pd.Series) and not times.index.equals(ev.index):
        t = ev["entity_id"].map(times)
    elif np.isscalar(times) or isinstance(times, (pd.Timestamp, pd.Timedelta)):
        t = pd.Series([times] * len(ev), index=ev.index)
    else:
        t = pd.Series(np.asarray(times), index=ev.index)
    if pd.api.types.is_datetime64_any_dtype(ev["available_time"]) or pd.api.types.is_datetime64_any_dtype(ev["event_time"]):
        ev["available_time"] = as_datetime(ev["available_time"])
        ev["event_time"] = as_datetime(ev["event_time"])
        t = as_datetime(t)
    ev.loc[m, "available_time"] = t[m]
    later = _later(ev["event_time"], ev["available_time"])
    ev["available_time"] = later.where(ev["available_time"].notna(), ev["available_time"])
    if "availability_basis" not in ev.columns:
        ev["availability_basis"] = "recorded"
    ev.loc[m, "availability_basis"] = basis
    return ev


def clock_manifest(events: pd.DataFrame) -> pd.DataFrame:
    """Per source: how many events have each availability basis.

    Report this table with any analysis that relies on availability filtering;
    it shows which sources had a real second clock and which were assumed.
    """
    ev = events.reset_index(drop=True)
    if "availability_basis" not in ev.columns:
        ev = ev.assign(availability_basis=np.where(ev["available_time"].isna(), "assumed", "recorded"))
    src = ev["source"] if "source" in ev.columns else pd.Series("unknown", index=ev.index)
    tab = pd.crosstab(src.rename("source"), ev["availability_basis"])
    tab["events"] = tab.sum(axis=1)
    unverified = [c for c in UNVERIFIED_BASES if c in tab.columns]
    tab["share_unverified"] = (tab[unverified].sum(axis=1) / tab["events"]).round(4) if unverified else 0.0
    return tab.reset_index()


def index_times_from_start(
    stays: pd.DataFrame,
    entity_column: str,
    start_column: Optional[str] = None,
    hours: float = 24.0,
    dataset: Union[str, DatasetSchema, None] = None,
) -> pd.DataFrame:
    """Prediction times a fixed number of hours after a start time.

    For datetime data pass ``start_column`` (for example ``intime``). For
    offset data pass the column holding the start offset in the dataset's own
    unit together with ``dataset`` (for example ``admittedat`` in
    AmsterdamUMCdb or ``icuoffset`` in SICdb), or leave ``start_column`` as
    ``None`` when offsets already start at zero (eICU-CRD). Offset results are
    in minutes.
    """
    ent = entity_column.lower()
    s = stays.copy()
    s.columns = [str(c).lower() for c in s.columns]
    if start_column is None:
        t = pd.Series(float(hours) * 60.0, index=s.index)
    else:
        start = s[start_column.lower()]
        schema = get_schema(dataset)
        if pd.api.types.is_numeric_dtype(start) and (schema is None or schema.is_offset):
            t = to_minutes(start, schema) if schema is not None else pd.to_numeric(start, errors="coerce")
            t = t + float(hours) * 60.0
        else:
            t = as_datetime(start) + pd.Timedelta(hours=hours)
    return pd.DataFrame({"entity_id": s[ent].values, "index_time": t.values}).drop_duplicates("entity_id")


def attach_entity(
    events_df: pd.DataFrame,
    stays: pd.DataFrame,
    from_column: str,
    to_column: str,
    start_column: str,
    end_column: str,
) -> pd.DataFrame:
    """Re-key hospital-level events to ICU stays by time overlap.

    Useful for MIMIC-IV laboratory events, which carry ``hadm_id`` but not
    ``stay_id``: each event is assigned to the stay of the same admission whose
    ``[start, end]`` interval contains its event time.
    """
    s = stays[[from_column, to_column, start_column, end_column]].copy()
    s.columns = ["entity_id", "_new", "_start", "_end"]
    m = events_df.merge(s, on="entity_id", how="inner")
    keep = (m["event_time"] >= m["_start"]) & (m["event_time"] <= m["_end"])
    m = m.loc[keep].copy()
    m["entity_id"] = m["_new"]
    return m.drop(columns=["_new", "_start", "_end"]).reset_index(drop=True)


def validate_events(events: pd.DataFrame) -> pd.DataFrame:
    """Check a canonical event frame and add optional columns that are missing."""
    required = ("entity_id", "variable", "value", "event_time")
    missing = [c for c in required if c not in events.columns]
    if missing:
        raise KeyError(f"events is missing required columns {missing}")
    ev = events.copy()
    is_dt = pd.api.types.is_datetime64_any_dtype(ev["event_time"])
    for c in ("available_time", "end_time"):
        if c not in ev.columns:
            ev[c] = pd.NaT if is_dt else np.nan
    if "source" not in ev.columns:
        ev["source"] = ev["variable"].astype(str)
    if "hindsight" not in ev.columns:
        ev["hindsight"] = False
    if "availability_basis" not in ev.columns:
        ev["availability_basis"] = np.where(ev["available_time"].isna(), "assumed", "recorded")
        ev.loc[ev["available_time"].isna() & ev["event_time"].isna(), "availability_basis"] = "missing"
        ev["available_time"] = ev["available_time"].where(ev["available_time"].notna(), ev["event_time"])
    return ev
