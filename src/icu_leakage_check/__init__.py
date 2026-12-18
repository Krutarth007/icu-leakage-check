"""icu-leakage-check: detect, explain and quantify data leakage in clinical prediction pipelines.

Quick start::

    from icu_leakage_check import audit

    result = audit(features, label="died", split="split", patient_id="patient_id",
                   index_time="prediction_time")
    print(result.summary())
    result.coverage()          # which checks ran, and why the others did not
    result.to_html("leakage_report.html")
"""

from ._version import __version__
from .audit import LeakageAudit, audit, audit_modes, audit_split
from .checks import DECLARATION_ITEMS, DEFAULT_CHECKS, Check, list_checks, register
from .cohort import CohortFlow
from .compare import inflation_summary, leakage_impact, leakage_impact_table
from .events import (
    assign_availability,
    attach_entity,
    clock_manifest,
    events_from_table,
    index_times_from_start,
    to_minutes,
    validate_events,
)
from .features import (
    aggregate_events,
    availability_sensitivity,
    build_window_features,
    make_feature_builder,
    select_events,
)
from .findings import AuditResult, Basis, Finding, LeakageError, Severity, Status, merge_results
from .io import check_schema, convert_to_parquet, find_table, list_tables, query_table, read_table
from .metrics import (
    auprc,
    auroc,
    bootstrap_ci,
    brier,
    calibration_slope_intercept,
    evaluate,
    expected_calibration_error,
    paired_bootstrap_difference,
)
from .outcomes import ascertainment_summary, kdigo_creatinine_aki, landmark_outcome
from .rules import RULESET_VERSION, ruleset_hash, rules_table
from .schemas import (
    EICU,
    MIMIC_IV,
    DatasetSchema,
    TableSpec,
    clock_atlas,
    find_proxy_items,
    flag_proxy_codes,
    get_schema,
    list_datasets,
    load_schema,
    register_schema,
)
from .splits import calendar_start_year, describe_split, group_split, site_split, temporal_split
from .taxonomy import FAMILIES, LEAKAGE_TYPES, taxonomy_table

__all__ = [
    "AuditResult", "Basis", "Check", "CohortFlow", "DECLARATION_ITEMS", "DEFAULT_CHECKS", "DatasetSchema", "EICU",
    "FAMILIES", "Finding", "LEAKAGE_TYPES", "LeakageAudit", "LeakageError", "MIMIC_IV", "RULESET_VERSION",
    "Severity", "Status", "TableSpec", "__version__", "aggregate_events", "ascertainment_summary",
    "assign_availability", "attach_entity", "audit", "audit_modes", "audit_split", "auprc", "auroc",
    "availability_sensitivity", "bootstrap_ci", "brier", "build_window_features", "calendar_start_year",
    "calibration_slope_intercept", "check_schema", "clock_atlas", "clock_manifest", "convert_to_parquet",
    "describe_split", "evaluate", "events_from_table", "expected_calibration_error", "find_proxy_items",
    "find_table", "flag_proxy_codes", "get_schema", "group_split", "index_times_from_start", "inflation_summary",
    "kdigo_creatinine_aki", "landmark_outcome", "leakage_impact", "leakage_impact_table", "list_checks",
    "list_datasets", "list_tables", "load_schema", "make_feature_builder", "merge_results",
    "paired_bootstrap_difference", "query_table", "read_table", "register", "register_schema", "rules_table",
    "ruleset_hash", "select_events", "site_split", "taxonomy_table", "temporal_split", "to_minutes",
    "validate_events",
]
