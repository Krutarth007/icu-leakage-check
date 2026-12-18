"""Catalogue of leakage mechanisms, the checks that detect them and how to score detection.

Each mechanism is a concrete pipeline practice (E01 to E17), linked to the
leakage types an audit should raise when it is present, the checks that can
raise them, the least evidence each check needs, and a plain description of
the clean and the leaky order of execution. Two supplementary items (S01,
S02) describe cohort and label practices that are not leakage of predictors
but change what is evaluated.

:func:`detection` scores an audit result against a mechanism with a fixed
rule: a mechanism counts as detected when a fail or warn finding of an
expected leakage type is raised, and the detection is classified by the
least evidence basis among those findings (``data`` < ``provenance`` <
``declaration``). Findings that rest only on a declaration are recorded
separately because the audit cannot verify them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .findings import BASIS_ORDER, AuditResult, Basis, Status


@dataclass(frozen=True)
class Mechanism:
    id: str
    name: str
    family: str
    leakage_types: Tuple[str, ...]
    checks: Tuple[str, ...]
    least_evidence: str
    question: str
    probast_ai_domain: str
    clean_order: str
    leaky_order: str
    single_change: bool = True
    note: str = ""
    variants: Dict[str, str] = field(default_factory=dict)


MECHANISMS: Dict[str, Mechanism] = {m.id: m for m in [
    Mechanism(
        "E01", "Patient overlap between training and test data", "Split integrity",
        ("ENTITY_OVERLAP",), ("entity_overlap", "duplicate_records"), Basis.DATA,
        "Were training and test sets split by patient, so that no patient contributes records to both?",
        "Analysis",
        "group all records of a patient, then split patients into training, validation and test",
        "split records (stays) at random, so repeat stays of a test patient can sit in training",
        variants={"E01b": "row-level random split evaluated as reported (changes the test population)"},
    ),
    Mechanism(
        "E02", "Look-ahead: features use data recorded after the prediction time", "Timing and event sequence",
        ("FUTURE_EVENT",), ("event_timing", "truncation_invariance"), Basis.PROVENANCE,
        "Is every feature computed only from data recorded up to the prediction time?",
        "Predictors",
        "filter events at the prediction time on availability time, prorate running intervals",
        "extend the feature horizon past the prediction time, all other settings unchanged (lookahead=)",
        note="An experiment that also switches the time basis or interval policy is a combined perturbation.",
    ),
    Mechanism(
        "E03", "Clinical-time filter ignoring when results became available", "Timing and event sequence",
        ("AVAILABILITY_LAG",), ("event_timing",), Basis.PROVENANCE,
        "Is every feature restricted to results available (stored, verified or issued) by the prediction time, "
        "not only charted before it?",
        "Predictors",
        "filter on availability time",
        "filter on clinical time (time_basis='event'), all other settings unchanged",
    ),
    Mechanism(
        "E04", "Full totals of intervals still running at the prediction time", "Timing and event sequence",
        ("INTERVAL_CROSSING",), ("event_timing",), Basis.PROVENANCE,
        "Are infusions, ventilation and other interval records still running at the prediction time truncated or prorated?",
        "Predictors",
        "prorate amounts and durations of running intervals at the prediction time",
        "keep full interval totals (interval_policy='keep'), all other settings unchanged",
    ),
    Mechanism(
        "E05", "Discharge fields and length of stay as predictors", "Feature content and hindsight",
        ("HINDSIGHT_VARIABLE", "OUTCOME_ENCODING"), ("hindsight_features", "single_feature_dominance"), Basis.DATA,
        "Are length of stay, discharge information and other end-of-stay fields excluded from the predictors?",
        "Predictors",
        "use only information available at the prediction time",
        "add discharge time, discharge location and length of stay to the predictors",
    ),
    Mechanism(
        "E06", "Observed-outcome column stored next to the predictors", "Feature content and hindsight",
        ("OUTCOME_ENCODING",), ("hindsight_features", "single_feature_dominance"), Basis.DATA,
        "Are observed-outcome fields (for example recorded hospital mortality in a severity table) excluded from "
        "the predictors? Predicted risk scores are first-day summaries, covered by E09.",
        "Predictors",
        "exclude columns that record the observed outcome",
        "add an observed-outcome column (for example eICU-CRD apachePatientResult.actualhospitalmortality)",
    ),
    Mechanism(
        "E07", "Diagnoses not available at the prediction time", "Feature content and hindsight",
        ("UNDATED_SOURCE", "HINDSIGHT_VARIABLE", "FUTURE_EVENT"), ("hindsight_features", "event_timing"), Basis.DATA,
        "Are current-admission diagnoses used only when time-stamped at or before the prediction time, and are "
        "undated billing codes taken only from earlier admissions?",
        "Predictors",
        "use diagnoses entered by the prediction time (time-stamped sources) or codes of earlier encounters",
        "add same-admission billing codes assigned after discharge, or diagnoses entered after the prediction time",
        note="Time-stamped diagnoses entered before the prediction time (for example eICU-CRD diagnosis rows with "
             "diagnosisoffset at or before it) are legitimate current-admission predictors.",
    ),
    Mechanism(
        "E08", "Care limitation and code status documented at any time", "Feature content and hindsight",
        ("OUTCOME_PROXY",), ("outcome_proxies", "event_timing"), Basis.DATA,
        "Are code status, care limitation and end-of-life documentation restricted to entries made before the "
        "prediction time, and is their use justified by the intended use?",
        "Predictors",
        "restrict proxies to documentation before the prediction time and report them as deliberate predictors",
        "use proxies documented at any time during the stay",
        variants={"E08b": "proxies restricted to documentation before the prediction time (legitimate; review flag)"},
    ),
    Mechanism(
        "E09", "First-day summaries used before the first day ends", "Feature content and hindsight",
        ("FIRST_DAY_SUMMARY", "COHORT_FUTURE_INFORMATION"), ("hindsight_features", "eligibility_timing", "cohort_selection"),
        Basis.PROVENANCE,
        "Are severity scores and predicted risks used only when their measurement window ends by the prediction time?",
        "Predictors",
        "recompute summaries over the window ending at the prediction time",
        "use first-day (24-hour) summaries in a model scored earlier",
        variants={"E09b": "early model on a cohort selected with information from the end of the first day"},
    ),
    Mechanism(
        "E10", "Instances already in the outcome at the prediction time", "Cohort and label definition",
        ("POST_OUTCOME_INSTANCE",), ("outcome_timing",), Basis.PROVENANCE,
        "Were instances that already had the outcome at the prediction time excluded?",
        "Outcome",
        "exclude instances with the outcome at or before the prediction time (for AKI, prevalent AKI by the "
        "creatinine criteria on values available by then)",
        "keep them as positives",
        variants={"E10b": "evaluated as reported (changes the test population)"},
    ),
    Mechanism(
        "E11", "Imputation and scaling fitted on all rows", "Pipeline and evaluation",
        ("PREPROCESSING_FIT",), ("preprocessing_fit",), Basis.PROVENANCE,
        "Were imputation, scaling and other preprocessing fitted on the training set only?",
        "Analysis",
        "split; fit imputer and scaler on training rows inside a Pipeline",
        "fit imputer and scaler on all rows; then split",
    ),
    Mechanism(
        "E12", "Feature selection on all rows", "Pipeline and evaluation",
        ("PREPROCESSING_FIT",), ("feature_selection", "preprocessing_fit", "declarations"), Basis.PROVENANCE,
        "Was feature selection performed on the training set only?",
        "Analysis",
        "split; rank features on training rows; select the top k",
        "rank features on all rows; select the top k; then split",
        note="Verifiable from a fitted scikit-learn selector or a selection specification; otherwise declaration only.",
    ),
    Mechanism(
        "E13", "Oversampling before the split", "Pipeline and evaluation",
        ("SYNTHETIC_IN_EVALUATION", "DUPLICATE_RECORD"), ("synthetic_samples", "duplicate_records"), Basis.DATA,
        "Was resampling (for example SMOTE) applied inside the training set only, with the test set untouched?",
        "Analysis",
        "split; apply the same oversampling (same method, k and ratio) to the training rows only",
        "oversample all rows; then split (synthetic rows reach the test set), or train on synthetic rows built "
        "with test patients and evaluate on real test rows",
        variants={"E13b": "synthetic rows kept in the test set, evaluated as reported"},
    ),
    Mechanism(
        "E14", "Decision threshold chosen on the test set", "Pipeline and evaluation",
        ("EVALUATION_REUSE",), ("threshold_selection", "declarations"), Basis.PROVENANCE,
        "Was the decision threshold chosen without the test set?",
        "Analysis",
        "choose the threshold on the validation split",
        "choose the threshold that is optimal on the test split",
    ),
    Mechanism(
        "E15", "Hyperparameters or final model chosen on the test set", "Pipeline and evaluation",
        ("EVALUATION_REUSE",), ("model_selection", "declarations"), Basis.PROVENANCE,
        "Were hyperparameters and the final model chosen without the test set?",
        "Analysis",
        "choose the configuration with the best validation score",
        "choose the configuration with the best test score",
        note="Verifiable from a tuning log with validation and test scores; otherwise declaration only.",
    ),
    Mechanism(
        "E16", "Temporal validation ordered by shifted dates", "Split integrity",
        ("SPLIT_ORDER",), ("temporal_order",), Basis.DATA,
        "If validation is called temporal, is it ordered by a calendar variable valid across patients (in "
        "MIMIC-IV, anchor_year_group), not by dates shifted per patient?",
        "Analysis",
        "order patients by the released calendar period",
        "order patients by shifted admission dates",
    ),
    Mechanism(
        "E17", "Internal data presented as external validation", "Split integrity",
        ("SITE_OVERLAP", "DATASET_OVERLAP", "ENTITY_OVERLAP"), ("site_overlap", "entity_overlap", "declarations"), Basis.DATA,
        "If validation is called external, does the external set share no hospitals, patients or collection "
        "period with the development data (MIMIC-III and MIMIC-IV overlap in 2008 to 2012)?",
        "Analysis",
        "hold out complete sites or use a disjoint dataset",
        "evaluate on a split that shares sites (or patients) with training and call it external",
    ),
    Mechanism(
        "S01", "Cohort restricted to instances whose outcome was recorded", "Cohort and label definition",
        ("COHORT_OUTCOME_COMPLETENESS",), ("cohort_selection",), Basis.PROVENANCE,
        "Are exclusions for a missing outcome reported separately from eligibility at the prediction time, and "
        "applied only to the analyses of that outcome?",
        "Participants and data sources",
        "define eligibility from information at the prediction time; handle missing outcomes as censored or by "
        "sensitivity analysis",
        "exclude instances without a recorded outcome as if it were an eligibility criterion",
        single_change=False,
    ),
    Mechanism(
        "S02", "Negative labels from incomplete ascertainment", "Cohort and label definition",
        ("LABEL_ASCERTAINMENT",), ("label_ascertainment",), Basis.PROVENANCE,
        "Are instances whose outcome window was not observed (no follow-up, no measurement) kept apart from "
        "observed negatives?",
        "Outcome",
        "label only observed events and observed non-events; report the rest",
        "count every instance without a recorded event as negative",
        single_change=False,
    ),
]}


def mechanism_table() -> pd.DataFrame:
    """The catalogue as a DataFrame, including the clean and leaky order of execution."""
    rows = []
    for m in MECHANISMS.values():
        rows.append({
            "id": m.id, "mechanism": m.name, "family": m.family, "leakage_types": ", ".join(m.leakage_types),
            "checks": ", ".join(m.checks), "least_evidence": m.least_evidence, "probast_ai_domain": m.probast_ai_domain,
            "clean": m.clean_order, "leaky": m.leaky_order, "variants": "; ".join(f"{k}: {v}" for k, v in m.variants.items()),
            "note": m.note,
        })
    return pd.DataFrame(rows)


def _base_id(mechanism: str) -> str:
    key = mechanism.strip().upper()
    if key in MECHANISMS:
        return key
    if key[:-1] in MECHANISMS:
        return key[:-1]
    raise KeyError(f"Unknown mechanism {mechanism!r}; known: {sorted(MECHANISMS)}")


def detection(result: AuditResult, mechanism: str) -> Dict[str, object]:
    """Score one audit result against a mechanism with the fixed detection rule.

    Returns ``detected`` (any fail or warn of an expected type),
    ``detected_verified`` (the same, excluding declarations),
    ``least_basis`` (data, provenance or declaration), the leakage types and
    checks that raised it, and ``other_types`` (problem types not expected
    for this mechanism, useful to count false alarms on negative controls).
    """
    m = MECHANISMS[_base_id(mechanism)]
    expected = set(m.leakage_types)
    probs = [f for f in result.findings if f.status in (Status.FAIL, Status.WARN)]
    hits = [f for f in probs if f.leakage_type in expected]
    verified = [f for f in hits if f.evidence_basis != Basis.DECLARATION]
    least = min((f.evidence_basis for f in hits), key=lambda b: BASIS_ORDER.get(b, 9)) if hits else None
    return {
        "mechanism": mechanism,
        "detected": bool(hits),
        "detected_verified": bool(verified),
        "least_basis": least,
        "types": sorted({f.leakage_type for f in hits}),
        "checks": sorted({f.check_id for f in hits}),
        "worst_severity": max((f.severity for f in hits), default=None).name.lower() if hits else None,
        "other_types": sorted({f.leakage_type for f in probs} - expected),
    }


def false_alarms(result: AuditResult, basis: Optional[str] = "verified") -> List[str]:
    """Problem leakage types raised on a pipeline believed clean (a negative control)."""
    return sorted({f.leakage_type for f in result.problems("info", basis=basis)})
