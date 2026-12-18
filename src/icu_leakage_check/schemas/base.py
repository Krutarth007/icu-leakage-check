"""Structures describing how each source table behaves in time.

A :class:`TableSpec` records which columns identify the patient and encounter,
which column carries the clinical time of an event (the first clock), which
carries the time it was stored or became available (the second clock), which
columns are only known in hindsight and which directly encode an outcome.
Checks and feature builders use these specifications to trace a feature back
to its source and decide whether it could have been known at the moment of
prediction.

A :class:`DatasetSchema` groups the table specifications of one database or
data model, together with how it represents time (datetimes or numeric
offsets), whether dates are shifted per patient, which columns give true
calendar periods, and how far the registry has been checked against real
data (``verification``):

``validated``
    Used end to end on the real database in published work.
``documented``
    Written from the database's public documentation; not yet run end to end.
``partial``
    Some column names could not be confirmed from public documentation; the
    registry lists candidate names and :func:`icu_leakage_check.io.check_schema`
    reports which ones a local copy actually has.

Any other source can be described with :meth:`DatasetSchema.from_dict` (for
example from a JSON file) without writing code.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Timing classes
TIMED = "timed"            # every row has an event time
DATE_ONLY = "date_only"    # rows only carry a calendar date
UNTIMED = "untimed"        # rows have no time; usually finalised at discharge
STATIC = "static"          # one row per patient/encounter/stay with descriptive fields
FIRST_DAY = "first_day"    # summaries of a fixed window from the start of the stay
LINKED = "linked"          # detail rows that inherit their time from a parent table
DICTIONARY = "dictionary"  # lookup tables with no patient data

TIMING_CLASSES = (TIMED, DATE_ONLY, UNTIMED, STATIC, FIRST_DAY, LINKED, DICTIONARY)

# Time representations
DATETIME = "datetime"
MINUTES = "minutes"
SECONDS = "seconds"
MILLISECONDS = "milliseconds"
HOURS = "hours"
TIME_KINDS = (DATETIME, MINUTES, SECONDS, MILLISECONDS, HOURS)
TO_MINUTES = {MINUTES: 1.0, SECONDS: 1.0 / 60.0, MILLISECONDS: 1.0 / 60000.0, HOURS: 60.0}

# Verification status of a registry
VALIDATED = "validated"
DOCUMENTED = "documented"
PARTIAL = "partial"

# Column roles reported by DatasetSchema.column_roles
ROLE_ID = "id"
ROLE_EVENT_TIME = "event_time"
ROLE_AVAILABLE_TIME = "available_time"
ROLE_END_TIME = "end_time"
ROLE_HINDSIGHT = "hindsight"
ROLE_OUTCOME = "outcome"
ROLE_FIRST_DAY = "first_day"
ROLE_CALENDAR = "calendar"
ROLE_VALUE = "value"
ROLE_OTHER = "other"


def _lt(values: Iterable[str]) -> Tuple[str, ...]:
    return tuple(str(v).lower() for v in values if v)


@dataclass(frozen=True)
class TableSpec:
    """Timing specification of one source table.

    Column names are stored in lower case. ``aliases`` maps a column named in
    this specification to alternative names used by other releases or local
    exports, for example ``{"labtime": ("report_time", "reporttime")}``; the
    first name present in the data is used.
    """

    name: str
    description: str
    timing: str
    module: Optional[str] = None
    id_columns: Tuple[str, ...] = ()
    entity_column: Optional[str] = None
    event_time: Optional[str] = None
    event_time_fallback: Optional[str] = None
    available_time: Optional[str] = None
    available_time_fallback: Optional[str] = None
    end_time: Optional[str] = None
    variable_column: Optional[str] = None
    value_column: Optional[str] = None
    wide_value_columns: Tuple[str, ...] = ()
    datetime_columns: Tuple[str, ...] = ()
    hindsight_columns: Tuple[str, ...] = ()
    outcome_columns: Tuple[str, ...] = ()
    first_day_columns: Tuple[str, ...] = ()
    calendar_columns: Tuple[str, ...] = ()
    proxy_text_columns: Tuple[str, ...] = ()
    code_columns: Tuple[str, ...] = ()
    whole_table_is_proxy: bool = False
    first_day_minutes: Optional[float] = None
    availability_delay_minutes: float = 0.0
    file_aliases: Tuple[str, ...] = ()
    availability_note: str = ""
    available_time_alternatives: Tuple[Tuple[str, str], ...] = ()
    aliases: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    notes: str = ""

    def __post_init__(self):
        if self.timing not in TIMING_CLASSES:
            raise ValueError(f"timing must be one of {TIMING_CLASSES}, got {self.timing!r}")

    @property
    def key(self) -> str:
        return self.name.lower()

    # ---------------------------------------------------------------- columns
    def alias_map(self) -> Dict[str, Tuple[str, ...]]:
        return {k: tuple(v) for k, v in self.aliases}

    def resolve(self, column: Optional[str], available: Iterable[str]) -> Optional[str]:
        """Return the name under which ``column`` (or one of its aliases) is present."""
        if not column:
            return None
        avail = {str(c).lower() for c in available}
        c = column.lower()
        if c in avail:
            return c
        for alt in self.alias_map().get(c, ()):
            if alt.lower() in avail:
                return alt.lower()
        return None

    def time_columns(self) -> List[str]:
        cols = [
            self.event_time,
            self.event_time_fallback,
            self.available_time,
            self.available_time_fallback,
            self.end_time,
        ]
        return [c for c in cols if c]

    def expected_columns(self) -> List[str]:
        """Columns this specification names, for conformance checks."""
        out: List[str] = []
        for c in (
            list(self.id_columns) + [self.entity_column] + self.time_columns()
            + [self.variable_column, self.value_column] + list(self.wide_value_columns)
            + list(self.hindsight_columns) + list(self.outcome_columns) + list(self.calendar_columns)
        ):
            if c and c not in out:
                out.append(c)
        return out

    def role_of(self, column: str) -> str:
        c = column.lower()
        if c in self.outcome_columns:
            return ROLE_OUTCOME
        if c in self.hindsight_columns:
            return ROLE_HINDSIGHT
        if c in self.first_day_columns:
            return ROLE_FIRST_DAY
        if c in self.calendar_columns:
            return ROLE_CALENDAR
        if c in self.id_columns:
            return ROLE_ID
        if c in (self.event_time, self.event_time_fallback):
            return ROLE_EVENT_TIME
        if c in (self.available_time, self.available_time_fallback):
            return ROLE_AVAILABLE_TIME
        if c == self.end_time:
            return ROLE_END_TIME
        if c == self.value_column or c in self.wide_value_columns:
            return ROLE_VALUE
        return ROLE_OTHER

    @property
    def has_availability_clock(self) -> bool:
        return bool(self.available_time or self.available_time_fallback)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["aliases"] = {k: list(v) for k, v in self.aliases}
        d["available_time_alternatives"] = {k: v for k, v in self.available_time_alternatives}
        return {k: v for k, v in d.items() if v not in (None, (), [], {}, "", False)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TableSpec":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise KeyError(f"Unknown TableSpec keys: {sorted(unknown)}")
        kw: Dict[str, Any] = {}
        for k, v in d.items():
            if k == "aliases":
                kw[k] = tuple((str(a).lower(), _lt(b if isinstance(b, (list, tuple)) else [b])) for a, b in dict(v).items())
            elif k == "available_time_alternatives":
                kw[k] = tuple((str(a).lower(), str(b)) for a, b in dict(v).items())
            elif k == "file_aliases":
                kw[k] = tuple(str(x) for x in (v if isinstance(v, (list, tuple)) else [v]))
            elif isinstance(v, (list, tuple)):
                kw[k] = _lt(v)
            elif k in ("name", "description", "timing", "module", "notes", "availability_note"):
                kw[k] = v
            elif k in ("first_day_minutes", "availability_delay_minutes", "whole_table_is_proxy"):
                kw[k] = v
            elif isinstance(v, str):
                kw[k] = v.lower()
            else:
                kw[k] = v
        kw.setdefault("description", "")
        return cls(**kw)


def spec(
    name: str,
    timing: str,
    description: str = "",
    **kw,
) -> TableSpec:
    """Build a :class:`TableSpec`, lower-casing column names and normalising tuples."""
    tuple_keys = {
        "id_columns", "wide_value_columns", "datetime_columns", "hindsight_columns", "outcome_columns",
        "first_day_columns", "calendar_columns", "proxy_text_columns", "code_columns", "file_aliases",
    }
    str_keys = {"entity_column", "event_time", "event_time_fallback", "available_time", "available_time_fallback",
                "end_time", "variable_column", "value_column"}
    out: Dict[str, Any] = {}
    for k, v in kw.items():
        if k in tuple_keys:
            out[k] = _lt(v)
        elif k in str_keys:
            out[k] = v.lower() if isinstance(v, str) else v
        elif k == "aliases":
            out[k] = tuple((a.lower(), _lt(b)) for a, b in dict(v).items())
        elif k == "available_time_alternatives":
            out[k] = tuple((a.lower(), b) for a, b in dict(v).items())
        else:
            out[k] = v
    return TableSpec(name=name, timing=timing, description=description, **out)


@dataclass
class DatasetSchema:
    """Registry of the tables of one database or data model."""

    name: str
    time_kind: str  # one of TIME_KINDS
    patient_id: str
    encounter_id: Optional[str]
    stay_id: Optional[str]
    site_id: Optional[str]
    tables: Dict[str, TableSpec] = field(default_factory=dict)
    first_day_minutes: float = 1440.0
    title: str = ""
    version: str = ""
    verification: str = DOCUMENTED
    date_shift: str = "none"  # "per_patient", "none" or "relative" (offsets from an origin)
    time_origin: str = ""
    calendar_columns: Tuple[str, ...] = ()
    modules: Tuple[str, ...] = ()
    aliases: Tuple[str, ...] = ()
    references: Tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self):
        if self.time_kind not in TIME_KINDS:
            raise ValueError(f"time_kind must be one of {TIME_KINDS}, got {self.time_kind!r}")

    # ------------------------------------------------------------- properties
    @property
    def is_offset(self) -> bool:
        """True when times are numeric offsets (converted to minutes in canonical events)."""
        return self.time_kind != DATETIME

    @property
    def minutes_per_unit(self) -> float:
        return TO_MINUTES.get(self.time_kind, 1.0)

    @property
    def shifts_dates_per_patient(self) -> bool:
        return self.date_shift == "per_patient"

    # ------------------------------------------------------------------ tables
    def add(self, table_spec: TableSpec) -> None:
        self.tables[table_spec.key] = table_spec

    def table(self, name: str) -> TableSpec:
        key = str(name).lower()
        for suffix in (".csv.gz", ".csv", ".parquet", ".ndjson", ".json"):
            if key.endswith(suffix):
                key = key[: -len(suffix)]
        if key not in self.tables:
            raise KeyError(f"{self.name} has no table named {name!r}")
        return self.tables[key]

    def has_table(self, name: str) -> bool:
        try:
            self.table(name)
            return True
        except KeyError:
            return False

    def table_names(self, include_dictionaries: bool = True) -> List[str]:
        return [
            t.name
            for t in self.tables.values()
            if include_dictionaries or t.timing != DICTIONARY
        ]

    def column_roles(self, column: str) -> List[Tuple[str, str]]:
        """Every (table, role) pair in which a column name appears with a known role."""
        c = column.lower()
        out = []
        for t in self.tables.values():
            role = t.role_of(c)
            if role != ROLE_OTHER:
                out.append((t.name, role))
        return out

    def hindsight_columns(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for t in self.tables.values():
            for c in t.hindsight_columns + t.outcome_columns:
                out.setdefault(c, []).append(t.name)
        return out

    # ---------------------------------------------------------------- exports
    def summary(self):
        import pandas as pd

        rows = []
        for t in self.tables.values():
            rows.append(
                {
                    "table": t.name,
                    "module": t.module,
                    "timing": t.timing,
                    "entity": t.entity_column,
                    "event_time": t.event_time,
                    "available_time": t.available_time or t.available_time_fallback,
                    "end_time": t.end_time,
                    "outcome_columns": ", ".join(t.outcome_columns),
                    "hindsight_columns": ", ".join(t.hindsight_columns),
                    "first_day_columns": len(t.first_day_columns),
                    "notes": t.notes,
                }
            )
        return pd.DataFrame(rows)

    def clock_table(self):
        """The two clocks of every table with patient data, for documentation."""
        import pandas as pd

        rows = []
        for t in self.tables.values():
            if t.timing == DICTIONARY:
                continue
            if t.timing in (UNTIMED, LINKED):
                clinical, available = "none", "none (finalised at or after discharge)" if t.timing == UNTIMED else "parent table"
            elif t.timing == STATIC:
                clinical, available = t.event_time or "none", "start of record; hindsight columns at discharge"
            elif t.timing == FIRST_DAY:
                fd = t.first_day_minutes or self.first_day_minutes
                clinical, available = "first-day window", f"end of window (minute {fd:g}); outcome columns never"
            else:
                clinical = t.event_time + (f" (else {t.event_time_fallback})" if t.event_time_fallback else "")
                if t.available_time:
                    available = t.available_time + (f" (else {t.available_time_fallback})" if t.available_time_fallback else "")
                elif t.availability_delay_minutes:
                    available = f"clinical time + {t.availability_delay_minutes:g} min (fixed delay)"
                elif t.timing == DATE_ONLY:
                    available = "end of the recorded day"
                else:
                    available = "none recorded (clinical time assumed)"
            rows.append({
                "dataset": self.name,
                "table": t.name,
                "timing": t.timing,
                "clinical_time": clinical,
                "availability_time": available,
                "end_time": t.end_time or "",
                "hindsight_or_outcome": ", ".join(t.outcome_columns + t.hindsight_columns),
                "availability_note": t.availability_note or t.notes,
            })
        return pd.DataFrame(rows)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "name": self.name, "title": self.title, "version": self.version, "verification": self.verification,
            "time_kind": self.time_kind, "date_shift": self.date_shift, "time_origin": self.time_origin,
            "patient_id": self.patient_id, "encounter_id": self.encounter_id, "stay_id": self.stay_id,
            "site_id": self.site_id, "first_day_minutes": self.first_day_minutes,
            "calendar_columns": list(self.calendar_columns), "modules": list(self.modules),
            "aliases": list(self.aliases), "references": list(self.references), "notes": self.notes,
            "tables": [t.to_dict() for t in self.tables.values()],
        }
        return d

    def to_json(self, path: Optional[str] = None, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(), indent=indent, default=list)
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def digest(self) -> str:
        """SHA-256 of the registry content, recorded in audit reports."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, default=list).encode()).hexdigest()

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DatasetSchema":
        """Build a registry from a dict, for example one loaded from JSON or YAML.

        Minimal example::

            {"name": "my-ehr", "time_kind": "datetime", "patient_id": "person_id",
             "encounter_id": "visit_id", "stay_id": null, "site_id": "hospital_id",
             "tables": [
               {"name": "labs", "timing": "timed", "entity_column": "visit_id",
                "event_time": "collected_at", "available_time": "resulted_at",
                "variable_column": "test", "value_column": "value"},
               {"name": "billing_dx", "timing": "untimed", "entity_column": "visit_id",
                "variable_column": "icd10"}
             ]}
        """
        d = dict(d)
        tables = d.pop("tables", [])
        if isinstance(tables, Mapping):
            tables = [dict(v, name=k) for k, v in tables.items()]
        kw: Dict[str, Any] = {}
        allowed = {f.name for f in fields(cls)} - {"tables"}
        unknown = set(d) - allowed
        if unknown:
            raise KeyError(f"Unknown DatasetSchema keys: {sorted(unknown)}")
        for k, v in d.items():
            if k in ("calendar_columns", "modules", "aliases", "references"):
                kw[k] = tuple(str(x) if k == "references" else str(x).lower() for x in (v or ()))
            elif k in ("patient_id", "encounter_id", "stay_id", "site_id"):
                kw[k] = v.lower() if isinstance(v, str) else v
            else:
                kw[k] = v
        kw.setdefault("encounter_id", None)
        kw.setdefault("stay_id", None)
        kw.setdefault("site_id", None)
        schema = cls(**kw)
        for t in tables:
            schema.add(TableSpec.from_dict(t))
        return schema

    @classmethod
    def from_json(cls, path: str) -> "DatasetSchema":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def parse_source(source: str) -> Tuple[str, Optional[str]]:
    """Split ``'table.column'`` or ``'table'`` into its parts.

    A trailing qualifier after a colon (``'diagnoses_icd.icd_code:prior'``) is
    ignored here; see :func:`source_qualifiers`.
    """
    s = str(source).strip().split(":", 1)[0]
    if "." in s:
        table, column = s.split(".", 1)
        return table.strip(), column.strip() or None
    return s, None


#: Qualifiers that may follow a source after a colon.
SOURCE_QUALIFIERS = {
    "prior": "taken only from encounters that ended before the current one",
    "at_index": "restricted by the analyst to entries available at or before the prediction time",
    "derived": "derived from other features already mapped to sources",
}


def source_qualifiers(source: str) -> List[str]:
    """Qualifiers of a source string, for example ``['prior']`` for ``'diagnoses_icd:prior'``.

    For compatibility with version 0.1, sources whose text contains ``prior``,
    ``previous``, ``history`` or ``pre_admission`` are also read as ``prior``.
    """
    s = str(source or "").lower()
    quals = []
    if ":" in s:
        quals = [q.strip() for q in s.split(":", 1)[1].split(",") if q.strip()]
    if any(t in s for t in ("prior", "previous", "history", "pre_admission", "preadmission")) and "prior" not in quals:
        quals.append("prior")
    return quals


def lower_tuple(values: Iterable[str]) -> Tuple[str, ...]:
    return tuple(v.lower() for v in values)
