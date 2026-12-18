"""Run a set of checks against one prediction dataset.

What goes in
------------
The audit takes the *prediction dataset*: one row per prediction instance with
the features the model sees, the label, the split assignment, identifiers and
the prediction time. Everything else is optional, and each optional input
unlocks the checks that need it. Inputs fall into three tiers:

``table``
    the feature table with identifiers, label, split, prediction time, a
    calendar variable and the stated validation design; what a reviewer
    usually receives.
``provenance``
    inputs that document how the table was built: the event rows each feature
    came from, a mapping from features to source columns, the feature-building
    function, the fitted preprocessing pipeline, model scores and threshold,
    tuning or selection logs, outcome and eligibility times, follow-up ends and
    a cohort flow.
``declaration``
    the analyst's statements about practices that left no trace in the inputs.

What comes out
--------------
An :class:`~icu_leakage_check.findings.AuditResult` with one finding per check
(or per leakage type within a check), each with a status, severity, evidence
basis, affected features and a recommended fix; one coverage record per check
saying whether it ran; and metadata recording the package version, the frozen
rule set and its hash, the registry digest and the evidence tier. Results
export to text, Markdown, HTML, JSON, a data frame and a one-page audit card.

``mode`` restricts the audit to a tier: ``"table"`` ignores provenance and
declarations even when supplied, ``"provenance"`` ignores declarations, and
``"full"`` (or ``"auto"``, the default) uses everything supplied. Running the
same pipeline in two modes shows what each tier of evidence adds.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import pandas as pd

from ._version import __version__
from .checks import CHECK_REGISTRY, DEFAULT_CHECKS, Check
from .context import INPUT_TIERS, AuditContext, build_context
from .findings import AuditResult, CheckRecord, Finding
from .rules import RULESET_VERSION, ruleset_hash, ruleset_overrides

_PROVENANCE_ARGS = [k for k, v in INPUT_TIERS.items() if v == "provenance"]


class LeakageAudit:
    """Audit a prediction dataset for data leakage.

    ``data`` holds one row per prediction instance: the features the model
    sees, the label, the split assignment and identifiers. Every other input
    is optional; each check runs when its inputs are present and is reported
    as skipped otherwise, so the report also shows what was *not* verified.

    Parameters
    ----------
    data:
        DataFrame with one row per prediction instance.
    label:
        Outcome column (binary 0/1 for the outcome-based checks).
    split:
        Column name or array assigning rows to train / valid / test. Common
        synonyms (``development``, ``holdout``, ``tuning``, ``held_out`` ...)
        are recognised.
    patient_id, encounter_id, stay_id, site_id:
        Identifier columns. With ``dataset`` set these default to the
        dataset's own identifiers when those columns exist.
    index_time:
        Prediction time of each row (datetime, or minutes for offset data).
    outcome_time, eligibility_time:
        Time the outcome occurred and time the row became eligible.
    calendar_time:
        Calendar variable for temporal ordering (``anchor_year_group`` for
        MIMIC-IV, ``hospitaldischargeyear`` for eICU-CRD).
    dataset:
        A registry name (see :func:`icu_leakage_check.schemas.list_datasets`),
        a :class:`~icu_leakage_check.schemas.DatasetSchema`, a JSON schema
        file, or ``None`` for any other source.
    feature_columns:
        Features the model uses. Defaults to every column that is not an
        identifier, time, label, split or score.
    feature_sources:
        Mapping from feature to ``"table.column"`` (or ``"table"``). Keys
        ending in ``*`` match prefixes, for example ``{"lab_*": "lab"}``.
        Append ``:prior`` when a feature comes only from earlier encounters
        (``"diagnoses_icd.icd_code:prior"``) and ``:at_index`` when it was
        restricted to entries available at the prediction time.
    events:
        Provenance log: the canonical event rows each feature was computed
        from (see :mod:`icu_leakage_check.events`).
    raw_events, feature_builder:
        Full event log and the function that turns events into features,
        used to test whether features change when future events are removed.
    preprocessor:
        Fitted scikit-learn transformer, selector or Pipeline to inspect.
    scores, threshold:
        Model scores (column or array) and the reported decision threshold.
    split_strategy:
        What the split claims to be: ``"random"``, ``"patient"``,
        ``"temporal"``, ``"site"``, ``"external"`` or ``"cross_validation"``.
    declarations:
        Practices that cannot be verified from the inputs, as True/False; see
        :data:`icu_leakage_check.checks.DECLARATION_ITEMS`.
    options:
        Per-check settings as ``{"check_id.option": value}``. Any change to a
        frozen threshold is recorded in the report.
    ruleset:
        Rule set version (``"2.1"``, the default, or ``"2.0"``). Each published
        rule set is frozen and hashed; the version and hash are in the report.
    cohort_flow:
        A :class:`~icu_leakage_check.cohort.CohortFlow` recording each
        eligibility step and when its information is known.
    tuning_log:
        DataFrame with one row per candidate configuration and columns
        ``valid_score``, ``test_score`` and ``selected``.
    feature_selection:
        ``{"selected": [...], "statistic": "auroc", "candidates": [...], "k": n}``
        describing a univariate feature selection to replay.
    followup_end, outcome_horizon, ascertainment:
        End of follow-up per row and the outcome window length in hours, or a
        column of ascertainment statuses from :mod:`icu_leakage_check.outcomes`.
    mode:
        ``"auto"`` (default), ``"table"``, ``"provenance"`` or ``"full"``.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        label: Optional[str] = None,
        split=None,
        *,
        patient_id: Optional[str] = None,
        encounter_id: Optional[str] = None,
        stay_id: Optional[str] = None,
        site_id: Optional[str] = None,
        index_time: Optional[str] = None,
        outcome_time: Optional[str] = None,
        eligibility_time: Optional[str] = None,
        calendar_time: Optional[str] = None,
        dataset=None,
        feature_columns: Optional[Sequence[str]] = None,
        feature_sources: Optional[Mapping[str, str]] = None,
        events: Optional[pd.DataFrame] = None,
        event_entity: Optional[str] = None,
        raw_events: Optional[pd.DataFrame] = None,
        feature_builder: Optional[Callable] = None,
        preprocessor: Any = None,
        preprocessor_columns: Optional[Sequence[str]] = None,
        scores=None,
        threshold: Optional[float] = None,
        split_strategy: Optional[str] = None,
        declarations: Optional[Mapping[str, Any]] = None,
        options: Optional[Mapping[str, Any]] = None,
        ruleset: Optional[str] = None,
        exclude_columns: Sequence[str] = (),
        cohort_flow: Any = None,
        tuning_log: Optional[pd.DataFrame] = None,
        feature_selection: Optional[Mapping[str, Any]] = None,
        followup_end: Optional[str] = None,
        outcome_horizon: Any = None,
        ascertainment: Optional[str] = None,
        mode: str = "auto",
    ):
        from .schemas import get_schema

        schema = get_schema(dataset)
        if schema is not None:
            cols = set(data.columns)
            patient_id = patient_id or (schema.patient_id if schema.patient_id in cols else None)
            encounter_id = encounter_id or (schema.encounter_id if schema.encounter_id and schema.encounter_id in cols else None)
            stay_id = stay_id or (schema.stay_id if schema.stay_id and schema.stay_id in cols else None)
            site_id = site_id or (schema.site_id if schema.site_id and schema.site_id in cols else None)
        supplied = dict(
            outcome_time=outcome_time, eligibility_time=eligibility_time, feature_sources=feature_sources,
            events=events, event_entity=event_entity, raw_events=raw_events, feature_builder=feature_builder,
            preprocessor=preprocessor, preprocessor_columns=preprocessor_columns, scores=scores, threshold=threshold,
            cohort_flow=cohort_flow, tuning_log=tuning_log, feature_selection=feature_selection,
            followup_end=followup_end, outcome_horizon=outcome_horizon, ascertainment=ascertainment,
            declarations=declarations,
        )
        self.supplied_inputs = sorted(
            k for k, v in supplied.items()
            if v is not None and not (isinstance(v, (dict, list, tuple)) and len(v) == 0)
        )
        if mode not in ("auto", "table", "provenance", "full"):
            raise ValueError("mode must be 'auto', 'table', 'provenance' or 'full'")
        # Columns named by provenance inputs stay out of the features even when the mode ignores them.
        hidden = [c for c in (outcome_time, eligibility_time, followup_end, ascertainment) if isinstance(c, str)]
        if isinstance(scores, str):
            hidden.append(scores)
        if mode == "table":
            for k in list(supplied):
                supplied[k] = None
        elif mode == "provenance":
            supplied["declarations"] = None
        self.mode = mode
        self.context: AuditContext = build_context(
            data, label=label, split=split, patient_id=patient_id, encounter_id=encounter_id,
            stay_id=stay_id, site_id=site_id, index_time=index_time, calendar_time=calendar_time, dataset=schema,
            feature_columns=feature_columns, split_strategy=split_strategy, options=options, ruleset=ruleset,
            extra_exclude=list(exclude_columns) + hidden, mode=mode, **supplied,
        )

    # ------------------------------------------------------------------ run
    def run(
        self,
        checks: Optional[Iterable[Union[str, Check, type]]] = None,
        skip: Iterable[str] = (),
    ) -> AuditResult:
        """Run the checks and return an :class:`AuditResult`."""
        instances = self._resolve(checks)
        skip = set(skip)
        findings: List[Finding] = []
        records: List[CheckRecord] = []
        for chk in instances:
            if chk.check_id in skip:
                continue
            fs, rec = chk.execute_with_record(self.context)
            findings.extend(fs)
            records.append(rec)
        return AuditResult(findings=findings, metadata=self._metadata(instances), checks=records)

    def _resolve(self, checks) -> List[Check]:
        if checks is None:
            return [c() for c in DEFAULT_CHECKS]
        out = []
        for c in checks:
            if isinstance(c, Check):
                out.append(c)
            elif isinstance(c, type) and issubclass(c, Check):
                out.append(c())
            elif isinstance(c, str):
                if c not in CHECK_REGISTRY:
                    raise KeyError(f"Unknown check {c!r}; available: {sorted(CHECK_REGISTRY)}")
                out.append(CHECK_REGISTRY[c]())
            else:
                raise TypeError(f"Cannot interpret check {c!r}")
        return out

    def _evidence_tier(self) -> str:
        ctx = self.context
        def present(v):
            if v is None:
                return False
            if isinstance(v, (dict, list, tuple)):
                return len(v) > 0
            return True

        prov = any(present(getattr(ctx, k, None)) for k in (
            "outcome_time", "eligibility_time", "events", "raw_events", "feature_builder", "preprocessor",
            "scores", "cohort_flow", "tuning_log", "feature_selection", "followup_end", "ascertainment",
        )) or bool(ctx.feature_sources)
        decl = bool(ctx.declarations)
        if prov and decl:
            return "provenance + declarations"
        if prov:
            return "provenance"
        if decl:
            return "table + declarations"
        return "table"

    def _metadata(self, instances: List[Check]) -> Dict[str, Any]:
        ctx = self.context
        splits = {}
        y = ctx.label_values()
        for s in ctx.split_names():
            m = ctx.split == s
            entry = {"rows": int(m.sum())}
            if y is not None and ctx.is_binary_label():
                entry["prevalence"] = round(float(y[m].mean()), 4)
            splits[s] = entry
        overrides = ruleset_overrides(ctx.options, ctx.ruleset)
        return {
            "package": "icu-leakage-check",
            "version": __version__,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ruleset_version": ctx.ruleset or RULESET_VERSION,
            "ruleset_sha256": ruleset_hash(ctx.options, ctx.ruleset),
            "ruleset_modified": bool(overrides),
            "ruleset_overrides": overrides,
            "mode": self.mode,
            "evidence_tier": self._evidence_tier(),
            "dataset": ctx.schema.name if ctx.schema else None,
            "dataset_verification": ctx.schema.verification if ctx.schema else None,
            "registry_sha256": ctx.schema.digest() if ctx.schema else None,
            "rows": int(len(ctx.data)),
            "features": int(len(ctx.feature_columns)),
            "label": ctx.label,
            "split_strategy": ctx.split_strategy,
            "splits": splits,
            "identifiers": {
                "patient_id": ctx.patient_id, "encounter_id": ctx.encounter_id,
                "stay_id": ctx.stay_id, "site_id": ctx.site_id,
            },
            "inputs_supplied": self.supplied_inputs,
            "inputs_used": {
                "index_time": ctx.index_time is not None,
                "outcome_time": ctx.outcome_time is not None,
                "eligibility_time": ctx.eligibility_time is not None,
                "events": ctx.events is not None,
                "feature_builder": ctx.feature_builder is not None,
                "preprocessor": ctx.preprocessor is not None,
                "scores": ctx.scores is not None,
                "feature_sources": len(ctx.feature_sources),
                "cohort_flow": ctx.cohort_flow is not None,
                "tuning_log": ctx.tuning_log is not None,
                "feature_selection": ctx.feature_selection is not None,
                "ascertainment": ctx.ascertainment is not None or ctx.followup_end is not None,
                "declarations": len(ctx.declarations),
            },
            "checks": [c.check_id for c in instances],
        }

    # --------------------------------------------------------------- config
    @classmethod
    def from_config(cls, config: Union[str, Path, Mapping[str, Any]], data: Optional[pd.DataFrame] = None, **overrides) -> "LeakageAudit":
        """Build an audit from a JSON file or dict.

        Keys mirror the constructor arguments. ``data``, ``events``,
        ``raw_events`` and ``tuning_log`` may be file paths (CSV or Parquet).
        Example::

            {"data": "features.parquet", "label": "died", "split": "split",
             "dataset": "eicu", "index_time": "index_offset",
             "feature_sources": {"apache_score": "apachePatientResult.apachescore"}}
        """
        if isinstance(config, (str, Path)):
            base = Path(config).parent
            with open(config, "r", encoding="utf-8") as fh:
                cfg = dict(json.load(fh))
        else:
            base = Path(".")
            cfg = dict(config)
        cfg.update(overrides)
        if data is None:
            if "data" not in cfg:
                raise KeyError("config needs a 'data' path or pass data=")
            data = _read_any(_resolve_path(cfg.pop("data"), base))
        else:
            cfg.pop("data", None)
        for key in ("events", "raw_events", "tuning_log"):
            if isinstance(cfg.get(key), str):
                cfg[key] = _read_any(_resolve_path(cfg[key], base))
        for key in ("html", "json", "markdown", "card", "fail_on", "fail_basis"):
            cfg.pop(key, None)
        return cls(data, **cfg)


def _resolve_path(p: str, base: Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (base / path)


def _read_any(path: Union[str, Path]) -> pd.DataFrame:
    p = str(path).lower()
    if p.endswith(".parquet"):
        return pd.read_parquet(path)
    if p.endswith((".csv", ".csv.gz")):
        return pd.read_csv(path, low_memory=False)
    if p.endswith((".pkl", ".pickle")):
        return pd.read_pickle(path)
    raise ValueError(f"Unsupported file type: {path}")


def audit(data: pd.DataFrame, label: Optional[str] = None, split=None, **kwargs) -> AuditResult:
    """One-call shortcut: ``audit(df, "label", "split", dataset="mimic-iv")``."""
    checks = kwargs.pop("checks", None)
    skip = kwargs.pop("skip", ())
    return LeakageAudit(data, label, split, **kwargs).run(checks=checks, skip=skip)


def audit_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    label: Optional[str] = None,
    valid: Optional[pd.DataFrame] = None,
    **kwargs,
) -> AuditResult:
    """Audit separate train / (valid) / test frames without combining them yourself."""
    parts = [train.assign(__split__="train"), test.assign(__split__="test")]
    if valid is not None:
        parts.insert(1, valid.assign(__split__="valid"))
    combined = pd.concat(parts, ignore_index=True)
    return audit(combined, label, "__split__", **kwargs)


def audit_modes(data: pd.DataFrame, label: Optional[str] = None, split=None,
                modes: Sequence[str] = ("table", "provenance", "full"), **kwargs) -> Dict[str, AuditResult]:
    """Run the same audit in several modes, to show what each tier of evidence adds."""
    checks = kwargs.pop("checks", None)
    skip = kwargs.pop("skip", ())
    return {m: LeakageAudit(data, label, split, mode=m, **kwargs).run(checks=checks, skip=skip) for m in modes}
