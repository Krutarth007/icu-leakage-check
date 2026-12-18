"""Schema registries for supported databases and data models.

Built-in registries cover MIMIC-III, MIMIC-IV, MIMIC-IV-ED, eICU-CRD,
AmsterdamUMCdb, HiRID, SICdb, the Zigong infection database, the OMOP Common
Data Model, the Medical Event Data Standard (MEDS) and flattened HL7 FHIR R4
resources. Any other source can be described in JSON and loaded with
:func:`load_schema`, or registered at run time with :func:`register_schema`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

from .amsterdamumcdb import AMSTERDAMUMCDB
from .base import (
    DATE_ONLY,
    DATETIME,
    DICTIONARY,
    DOCUMENTED,
    FIRST_DAY,
    HOURS,
    LINKED,
    MILLISECONDS,
    MINUTES,
    PARTIAL,
    SECONDS,
    SOURCE_QUALIFIERS,
    STATIC,
    TIMED,
    UNTIMED,
    VALIDATED,
    DatasetSchema,
    TableSpec,
    parse_source,
    source_qualifiers,
    spec,
)
from .codes import (
    PROXY_CODES,
    find_proxy_items,
    flag_proxy_codes,
    match_proxy_code,
    match_proxy_feature_name,
    match_proxy_text,
)
from .eicu import EICU
from .fhir import FHIR
from .hirid import HIRID
from .meds import MEDS
from .mimic_iii import MIMIC_III
from .mimic_iv import MIMIC_IV
from .mimic_iv_ed import MIMIC_IV_ED
from .omop import OMOP
from .sicdb import SICDB
from .zigong import ZIGONG

BUILTIN_SCHEMAS: List[DatasetSchema] = [
    MIMIC_IV, EICU, MIMIC_III, MIMIC_IV_ED, AMSTERDAMUMCDB, HIRID, SICDB, ZIGONG, OMOP, MEDS, FHIR,
]

_REGISTRY: Dict[str, DatasetSchema] = {}


def _index(schema: DatasetSchema) -> None:
    for key in (schema.name,) + tuple(schema.aliases):
        _REGISTRY[str(key).strip().lower()] = schema


for _s in BUILTIN_SCHEMAS:
    _index(_s)


def register_schema(schema: Union[DatasetSchema, dict], overwrite: bool = False) -> DatasetSchema:
    """Make a registry available by name to every function that takes ``dataset=``."""
    if isinstance(schema, dict):
        schema = DatasetSchema.from_dict(schema)
    key = schema.name.strip().lower()
    if key in _REGISTRY and not overwrite and _REGISTRY[key] is not schema:
        raise ValueError(f"A schema named {schema.name!r} is already registered; pass overwrite=True to replace it")
    _index(schema)
    return schema


def load_schema(path: str, register: bool = True) -> DatasetSchema:
    """Load a registry from a JSON file (or YAML, when PyYAML is installed)."""
    p = str(path).lower()
    if p.endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("Reading YAML schemas needs PyYAML: pip install pyyaml") from exc
        with open(path, "r", encoding="utf-8") as fh:
            schema = DatasetSchema.from_dict(yaml.safe_load(fh))
    else:
        schema = DatasetSchema.from_json(path)
    if register:
        register_schema(schema, overwrite=True)
    return schema


def get_schema(dataset: Union[str, DatasetSchema, None]) -> Optional[DatasetSchema]:
    """Return the registry for a dataset name, a registry itself, or ``None`` for generic data.

    A path to a ``.json``, ``.yaml`` or ``.yml`` file is loaded as a custom registry.
    """
    if dataset is None:
        return None
    if isinstance(dataset, DatasetSchema):
        return dataset
    key = str(dataset).strip().lower()
    if key in ("", "none", "generic"):
        return None
    if key in _REGISTRY:
        return _REGISTRY[key]
    if key.endswith((".json", ".yaml", ".yml")):
        return load_schema(str(dataset))
    raise ValueError(
        f"Unknown dataset {dataset!r}. Built-in: {', '.join(s.name for s in BUILTIN_SCHEMAS)}; "
        "pass a DatasetSchema, a JSON schema file, or None for generic data."
    )


def list_datasets():
    """Built-in and registered registries with their time representation and verification status."""
    import pandas as pd

    seen, rows = set(), []
    for s in list(BUILTIN_SCHEMAS) + list(_REGISTRY.values()):
        if id(s) in seen:
            continue
        seen.add(id(s))
        tables = [t for t in s.tables.values() if t.timing != DICTIONARY]
        rows.append({
            "dataset": s.name,
            "title": s.title,
            "version": s.version,
            "verification": s.verification,
            "time": s.time_kind,
            "date_shift": s.date_shift,
            "tables": len(s.tables),
            "data_tables": len(tables),
            "tables_with_availability_clock": sum(1 for t in tables if t.has_availability_clock),
            "calendar_columns": ", ".join(s.calendar_columns),
        })
    return pd.DataFrame(rows)


def clock_atlas(datasets=None):
    """The two clocks of every table of the given (default: all built-in) registries."""
    import pandas as pd

    schemas = [get_schema(d) for d in datasets] if datasets else BUILTIN_SCHEMAS
    return pd.concat([s.clock_table() for s in schemas], ignore_index=True)


__all__ = [
    "AMSTERDAMUMCDB", "BUILTIN_SCHEMAS", "DATETIME", "DATE_ONLY", "DICTIONARY", "DOCUMENTED", "EICU", "FHIR",
    "FIRST_DAY", "HIRID", "HOURS", "LINKED", "MEDS", "MILLISECONDS", "MIMIC_III", "MIMIC_IV", "MIMIC_IV_ED",
    "MINUTES", "OMOP", "PARTIAL", "PROXY_CODES", "SECONDS", "SICDB", "SOURCE_QUALIFIERS", "STATIC", "TIMED",
    "UNTIMED", "VALIDATED", "ZIGONG", "DatasetSchema", "TableSpec", "clock_atlas", "find_proxy_items",
    "flag_proxy_codes", "get_schema", "list_datasets", "load_schema", "match_proxy_code",
    "match_proxy_feature_name", "match_proxy_text", "parse_source", "register_schema", "source_qualifiers", "spec",
]
