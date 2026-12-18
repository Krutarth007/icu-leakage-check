"""Cohort and label definition: eligibility and ascertainment."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from ..findings import Basis, Finding, Severity, Status
from ..outcomes import INCOMPLETE_STATUSES
from .base import Check, fraction, need, register

_FAMILY = "Cohort and label definition"


@register
class CohortSelectionCheck(Check):
    check_id = "cohort_selection"
    leakage_type = "COHORT_FUTURE_INFORMATION"
    title = "Cohort criteria and the time their information is known"
    description = (
        "Reads a CohortFlow and reports steps that use information from after the prediction time (leakage) "
        "and steps that restrict the cohort to instances whose outcome was recorded later (a change of the "
        "evaluated population that must be reported separately from landmark eligibility)."
    )
    family = _FAMILY
    covers = ("COHORT_FUTURE_INFORMATION", "COHORT_OUTCOME_COMPLETENESS")
    basis = Basis.PROVENANCE
    inputs = ("cohort_flow (a CohortFlow)",)

    def missing_inputs(self, ctx):
        out: List[str] = []
        need(ctx.cohort_flow is not None, "cohort_flow", out)
        return out

    def run(self, ctx):
        flow = ctx.cohort_flow
        steps = getattr(flow, "steps", [])
        table = flow.table() if hasattr(flow, "table") else pd.DataFrame()
        future = [s for s in steps if s.information == "after_prediction" and s.excluded > 0]
        completeness = [s for s in steps if s.information == "outcome_completeness" and s.excluded > 0]
        ev = {"steps": table.to_dict(orient="records") if not table.empty else [], "affected_kind": "step"}
        findings: List[Finding] = []
        if future:
            n = sum(s.excluded for s in future)
            findings.append(self.finding(
                Status.FAIL, Severity.HIGH,
                f"{len(future)} cohort step(s) use information from after the prediction time and exclude {n:,} "
                "records: " + "; ".join(f"{s.name} ({s.excluded:,})" for s in future),
                evidence=ev, affected=[s.name for s in future], leakage_type="COHORT_FUTURE_INFORMATION",
            ))
        else:
            findings.append(self.passed(
                "Every cohort criterion uses information known at or before the prediction time.", ev,
                leakage_type="COHORT_FUTURE_INFORMATION",
            ))
        if completeness:
            n = sum(s.excluded for s in completeness)
            scope = "; ".join(f"{s.name} ({s.excluded:,}; applies to {', '.join(s.applies_to) or 'all outcomes'})" for s in completeness)
            findings.append(self.finding(
                Status.WARN, Severity.MEDIUM,
                f"{len(completeness)} cohort step(s) keep only records whose outcome was recorded later, excluding "
                f"{n:,}: {scope}. This is not landmark eligibility; report it separately.",
                evidence=ev, affected=[s.name for s in completeness], leakage_type="COHORT_OUTCOME_COMPLETENESS",
            ))
        else:
            findings.append(self.passed(
                "No cohort step restricts the cohort on outcome completeness.", ev,
                leakage_type="COHORT_OUTCOME_COMPLETENESS",
            ))
        return findings


@register
class LabelAscertainmentCheck(Check):
    check_id = "label_ascertainment"
    leakage_type = "LABEL_ASCERTAINMENT"
    title = "Negative labels from incomplete ascertainment"
    description = (
        "Counts instances labelled negative whose outcome was not ascertained: follow-up ended before the "
        "outcome window closed, nothing able to detect the outcome was measured, or a competing death came "
        "first. Uses either an ascertainment status column (as produced by icu_leakage_check.outcomes) or the "
        "end of follow-up and the outcome horizon."
    )
    family = _FAMILY
    covers = ("LABEL_ASCERTAINMENT",)
    basis = Basis.PROVENANCE
    inputs = ("binary label", "ascertainment status column, or followup_end with outcome_horizon and index_time")

    def missing_inputs(self, ctx):
        out: List[str] = []
        need(ctx.is_binary_label(), "binary 0/1 label", out)
        has_status = ctx.ascertainment is not None
        has_fu = ctx.followup_end is not None and ctx.outcome_horizon is not None and ctx.index_time is not None
        need(has_status or has_fu, "ascertainment, or followup_end with outcome_horizon and index_time", out)
        return out

    def run(self, ctx):
        y = ctx.label_values()
        neg = y == 0
        if ctx.ascertainment is not None:
            st = ctx.data[ctx.ascertainment].astype(str)
            incomplete = neg & st.isin(INCOMPLETE_STATUSES + ("censored", "unmeasured", "incomplete"))
            by = st[incomplete].value_counts().to_dict()
            source = f"status column '{ctx.ascertainment}'"
        else:
            it = ctx.data[ctx.index_time]
            fu = ctx.data[ctx.followup_end]
            h = ctx.outcome_horizon
            if pd.api.types.is_datetime64_any_dtype(it):
                H = h if isinstance(h, pd.Timedelta) else pd.Timedelta(hours=float(h))
            else:
                H = float(h) * 60.0 if not isinstance(h, pd.Timedelta) else h.total_seconds() / 60.0
            incomplete = neg & fu.notna() & it.notna() & (fu < it + H)
            by = {"followup_ended_before_window": int(incomplete.sum())}
            source = f"followup_end '{ctx.followup_end}' with a {h}-hour horizon"
        n_neg = int(neg.sum())
        n_inc = int(incomplete.sum())
        frac = fraction(n_inc, n_neg)
        ev = {"negatives": n_neg, "incomplete_negatives": n_inc, "fraction_of_negatives": round(frac, 4),
              "by_reason": {str(k): int(v) for k, v in by.items()}, "source": source, "affected_kind": "row"}
        warn_at = float(self.opt(ctx, "warn_fraction"))
        fail_at = float(self.opt(ctx, "fail_fraction"))
        msg = (f"{n_inc:,} of {n_neg:,} negative labels ({frac:.1%}) were not ascertained "
               f"({', '.join(f'{k}: {v:,}' for k, v in ev['by_reason'].items())}).")
        if n_inc and frac >= fail_at:
            return [self.finding(Status.FAIL, Severity.MEDIUM, msg, evidence=ev,
                                 affected=[str(i) for i in ctx.data.index[incomplete][:10]])]
        if n_inc and frac >= warn_at:
            return [self.finding(Status.WARN, Severity.LOW, msg, evidence=ev,
                                 affected=[str(i) for i in ctx.data.index[incomplete][:10]])]
        return [self.passed(
            f"Negative labels were ascertained ({n_inc:,} of {n_neg:,} incomplete, below {warn_at:.0%}).", ev)]
