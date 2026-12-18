"""The frozen rule set: every threshold and pattern list the checks use.

A rule set is versioned and hashed so that an audit report can be traced to
the exact rules that produced it. Thresholds can be overridden per audit with
``options={"check_id.option": value}``; any override is recorded in the
report metadata, and the report then states that a modified rule set was used.

Changing a default value here is a change to the rule set and must come with a
new ``RULESET_VERSION`` and an entry in ``docs/RULESET.md``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping, Optional

#: Rule set used when an audit does not name one.
RULESET_VERSION = "2.1"

#: Thresholds of rule set 2.0, keyed ``"check_id.option"``. Frozen; kept byte for byte so that
#: ``ruleset="2.0"`` reproduces 2.0 audits and their hash.
_THRESHOLDS_2_0: Dict[str, Any] = {
    # split integrity
    "duplicate_records.decimals": 6,
    "duplicate_records.min_non_null": 3,
    "duplicate_records.fail_fraction": 0.01,
    # timing
    "event_timing.assumed_availability_note_fraction": 0.0,
    "truncation_invariance.sample_size": 2000,
    "truncation_invariance.random_state": 42,
    "truncation_invariance.max_changed_fraction": 0.0,
    "outcome_timing.min_gap_hours": 0.0,
    # feature content
    "outcome_proxies.max_levels": 200,
    "single_feature_dominance.critical_auroc": 0.98,
    "single_feature_dominance.high_auroc": 0.90,
    "single_feature_dominance.max_levels": 20,
    "single_feature_dominance.min_rows": 30,
    "missingness_proxy.high_auroc": 0.92,
    "missingness_proxy.warn_auroc": 0.80,
    "missingness_proxy.min_missing_fraction": 0.01,
    # pipeline
    "preprocessing_fit.rtol": 1e-5,
    "preprocessing_fit.atol": 1e-8,
    "feature_selection.min_overlap_gain": 1,
    "model_selection.tolerance": 1e-9,
    "synthetic_samples.min_rows_per_column": 20,
    "synthetic_samples.integer_purity": 0.995,
    "synthetic_samples.min_fraction": 0.05,
    "synthetic_samples.max_queries": 300,
    "synthetic_samples.random_state": 0,
    "threshold_selection.tolerance": 1e-6,
    # cohort and label
    "label_ascertainment.warn_fraction": 0.01,
    "label_ascertainment.fail_fraction": 0.10,
}

#: Rule set 2.1 adds two settings to the segment test of ``synthetic_samples`` (see docs/RULESET.md).
#: The test asks whether rows of one class lie exactly between two neighbours of that class, the trace of
#: interpolating oversamplers. On real ICU data, rule set 2.0 raised false findings on clean MIMIC-IV
#: pipelines: the test ran on two summaries of one variable (``heart_rate__last`` and ``heart_rate__max``),
#: which are equal whenever the last value is the maximum, so those rows all lie on one line; and rounded
#: clinical values line up by chance more often in a denser (larger) class. 2.1 counts columns that are equal
#: in many rows once, and requires the signal to be specific to the tested class (the contrast the
#: integer-value test already used), compared with the other class on the same columns at the same density.
_CHANGES_2_1: Dict[str, Any] = {
    "synthetic_samples.segment_class_contrast": True,
    "synthetic_samples.segment_max_tie_fraction": 0.05,
}

#: Every published rule set.
RULESETS: Dict[str, Dict[str, Any]] = {
    "2.0": _THRESHOLDS_2_0,
    "2.1": {**_THRESHOLDS_2_0, **_CHANGES_2_1},
}

#: Default thresholds (the rule set named by ``RULESET_VERSION``).
DEFAULT_THRESHOLDS: Dict[str, Any] = RULESETS[RULESET_VERSION]


def resolve_ruleset(version: Optional[str] = None) -> str:
    """Return a valid rule set version (the default when ``None``)."""
    v = RULESET_VERSION if version is None else str(version)
    if v not in RULESETS:
        raise ValueError(f"Unknown rule set {v!r}; available: {', '.join(RULESETS)}")
    return v


#: Thresholds whose default changed from icu-leakage-check 0.1.0 (none changed; new keys only).
CHANGED_SINCE_0_1_0: Dict[str, Any] = {}


def _pattern_payload() -> Dict[str, Any]:
    from .schemas.codes import (
        HINDSIGHT_NAME_PATTERNS,
        OUTCOME_NAME_PATTERNS,
        PROXY_CODES,
        PROXY_TEXT_PATTERNS,
    )

    return {
        "proxy_codes": [(p.code, p.system, p.prefix, p.strength) for p in PROXY_CODES],
        "proxy_text": [p for p, _ in PROXY_TEXT_PATTERNS],
        "outcome_names": [p for p, _ in OUTCOME_NAME_PATTERNS],
        "hindsight_names": [p for p, _ in HINDSIGHT_NAME_PATTERNS],
    }


def ruleset_payload(overrides: Optional[Mapping[str, Any]] = None, version: Optional[str] = None) -> Dict[str, Any]:
    """Everything that defines the rule set, as a JSON-serialisable dict."""
    v = resolve_ruleset(version)
    th = dict(RULESETS[v])
    if overrides:
        th.update({k: x for k, x in overrides.items() if "." in str(k)})
    return {"version": v, "thresholds": dict(sorted(th.items())), "patterns": _pattern_payload()}


def ruleset_hash(overrides: Optional[Mapping[str, Any]] = None, version: Optional[str] = None) -> str:
    """SHA-256 of the rule set (thresholds and pattern lists)."""
    text = json.dumps(ruleset_payload(overrides, version), sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def threshold(options: Mapping[str, Any], check_id: str, name: str, default: Any = None,
              version: Optional[str] = None) -> Any:
    """Look up ``check_id.name`` in audit options, then in the rule set."""
    key = f"{check_id}.{name}"
    if key in options:
        return options[key]
    table = RULESETS[resolve_ruleset(version)]
    if key in table:
        return table[key]
    return default


def ruleset_overrides(options: Mapping[str, Any], version: Optional[str] = None) -> Dict[str, Any]:
    """Options that change a frozen threshold (unknown check options are listed too)."""
    table = RULESETS[resolve_ruleset(version)]
    out = {}
    for k, v in (options or {}).items():
        if "." not in str(k):
            continue
        if k not in table or table[k] != v:
            out[k] = v
    return out


def rules_table(version: Optional[str] = None):
    """The thresholds of a rule set as a DataFrame."""
    import pandas as pd

    rows = []
    for k, v in RULESETS[resolve_ruleset(version)].items():
        check, opt = k.split(".", 1)
        rows.append({"check_id": check, "option": opt, "default": repr(v)})
    return pd.DataFrame(rows)
