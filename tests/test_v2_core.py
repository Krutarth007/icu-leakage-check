"""Rule set, evidence basis, coverage, modes, errors and verdicts."""

import numpy as np
import pandas as pd
import pytest

from icu_leakage_check import LeakageAudit, LeakageError, audit, audit_modes
from icu_leakage_check.checks import Check, register
from icu_leakage_check.findings import Basis, Status
from icu_leakage_check.rules import DEFAULT_THRESHOLDS, RULESET_VERSION, ruleset_hash, ruleset_overrides


def test_ruleset_hash_is_stable_and_changes_with_overrides():
    assert ruleset_hash() == ruleset_hash()
    assert ruleset_hash({"single_feature_dominance.high_auroc": 0.85}) != ruleset_hash()
    assert ruleset_overrides({"single_feature_dominance.high_auroc": 0.90}) == {}
    assert ruleset_overrides({"single_feature_dominance.high_auroc": 0.85}) == {"single_feature_dominance.high_auroc": 0.85}


def test_report_records_ruleset_and_overrides(cohort):
    r = audit(cohort, "died", "uniquepid", checks=["single_feature_dominance"])
    assert r.metadata["ruleset_version"] == RULESET_VERSION and not r.metadata["ruleset_modified"]
    r2 = audit(cohort, "died", options={"single_feature_dominance.high_auroc": 0.6}, checks=["single_feature_dominance"])
    assert r2.metadata["ruleset_modified"] and r2.metadata["ruleset_sha256"] != r.metadata["ruleset_sha256"]


def test_frozen_thresholds_are_used(cohort):
    cohort["near_copy"] = cohort["died"] * 0.9 + np.random.default_rng(0).normal(0, 0.25, len(cohort))
    r = audit(cohort, "died", feature_columns=["near_copy", "age"], checks=["single_feature_dominance"])
    assert DEFAULT_THRESHOLDS["single_feature_dominance.high_auroc"] == 0.90
    assert any(f.status in (Status.FAIL, Status.WARN) for f in r.findings)


def test_errors_are_reported_as_errors_not_skips(cohort):
    @register
    class Broken(Check):
        check_id = "broken_example"
        leakage_type = "FUTURE_EVENT"
        title = "Broken"
        family = "Timing and event sequence"
        covers = ("FUTURE_EVENT",)

        def run(self, ctx):
            raise RuntimeError("boom")

    r = audit(cohort, "died", checks=["broken_example", "entity_overlap"], patient_id="uniquepid")
    rec = {c.check_id: c for c in r.checks}
    assert rec["broken_example"].status == Status.ERROR and not rec["broken_example"].executed
    assert "boom" in rec["broken_example"].error
    assert r.check_counts["error"] == 1


def test_coverage_lists_every_check_and_missing_inputs(cohort):
    cohort["split"] = np.where(cohort["uniquepid"].str[-1].isin(list("01")), "test", "train")
    r = audit(cohort, "died", "split", patient_id="uniquepid", exclude_columns=["death_offset"])
    cov = r.coverage()
    assert len(cov) == len(r.checks) == 20
    ev = cov.set_index("check_id").loc["event_timing"]
    assert not ev["executed"] and "events" in ev["missing_inputs"]
    tc = r.type_coverage()
    assert set(tc["verification"]) <= {"verified", "partial", "declared", "not verified"}
    assert tc.set_index("leakage_type").loc["AVAILABILITY_LAG", "verification"] == "not verified"
    assert tc.set_index("leakage_type").loc["ENTITY_OVERLAP", "verification"] == "verified"


def test_declarations_are_marked_and_kept_apart(cohort):
    cohort["split"] = np.where(cohort.index % 5 == 0, "test", "train")
    cohort["split"] = np.where(cohort["uniquepid"].str[-1].isin(list("01")), "test", "train")
    r = audit(cohort, "died", "split", patient_id="uniquepid", exclude_columns=["death_offset"],
              calendar_time="hospitaldischargeyear",
              declarations={"hyperparameters_tuned_without_test": False, "test_set_used_once": True})
    decl = r.by_check("declarations")
    assert all(f.evidence_basis == Basis.DECLARATION for f in decl)
    assert r.problems(basis="declaration") and not r.problems(basis="verified")
    assert r.to_dict()["summary"]["verdict"].startswith("Review needed (declared")
    tc = r.type_coverage().set_index("leakage_type")
    assert tc.loc["EVALUATION_REUSE", "verification"] == "declared"


def test_modes_restrict_inputs_and_hide_provenance_columns(cohort, events_for):
    from icu_leakage_check import build_window_features

    idx = cohort[["patientunitstayid", "index_offset"]].rename(columns={"patientunitstayid": "entity_id", "index_offset": "index_time"})
    feats, prov = build_window_features(events_for, idx, cutoff="none", return_provenance=True)
    df = cohort.merge(feats, left_on="patientunitstayid", right_index=True, how="left")
    res = audit_modes(df, "died", dataset="eicu", index_time="index_offset", outcome_time="death_offset",
                      events=prov, declarations={"test_set_used_once": True})
    assert res["table"].metadata["evidence_tier"] == "table"
    assert res["provenance"].metadata["evidence_tier"] == "provenance"
    assert res["full"].metadata["evidence_tier"] == "provenance + declarations"
    assert "death_offset" not in LeakageAudit(df, "died", dataset="eicu", index_time="index_offset",
                                              outcome_time="death_offset", mode="table").context.feature_columns
    t = {f.leakage_type for f in res["table"].problems()}
    p = {f.leakage_type for f in res["provenance"].problems()}
    assert "FUTURE_EVENT" not in t and "FUTURE_EVENT" in p
    assert res["table"].by_check("event_timing")[0].status == Status.SKIPPED


def test_raise_for_problems(cohort):
    cohort["split"] = np.where(np.arange(len(cohort)) % 4 == 0, "test", "train")  # row split, patients overlap
    r = audit(cohort, "died", "split", patient_id="uniquepid", checks=["entity_overlap"])
    with pytest.raises(LeakageError) as e:
        r.raise_for_problems("high")
    assert e.value.result is r
    clean = audit(cohort.assign(split=lambda d: np.where(d["uniquepid"].str[-1].isin(list("01")), "test", "train")),
                  "died", "split", patient_id="uniquepid", checks=["entity_overlap"])
    assert clean.raise_for_problems("high") is clean


def test_card_and_reports_render(cohort):
    cohort["split"] = np.where(cohort["uniquepid"].str[-1].isin(list("01")), "test", "train")
    r = audit(cohort, "died", "split", patient_id="uniquepid", dataset="eicu")
    card = r.to_card()
    assert "Leakage audit card" in card and "Not verified" in card and "not a certificate" in card
    html = r.to_card(fmt="html")
    assert html.startswith("<!doctype html>") and "Coverage" in html
    md = r.to_markdown()
    assert "## Coverage" in md and f"rule set {RULESET_VERSION}" in md
    assert "Checks:" in r.summary()
    d = r.to_dict()
    assert d["checks"] and d["type_coverage"] and d["summary"]["check_counts"]
