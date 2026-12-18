"""The ICU-LEAK checklist: one yes-or-no question per leakage mechanism.

The checklist is a governance and reporting artefact, separate from the audit
software. Authors, reviewers and procurement or governance teams can answer it
for any model, including proprietary models they cannot run the audit on.
When an audit result is available, :func:`checklist` fills in what the audit
verified for each item, so the answers can cite evidence: ``verified pass``,
``verified fail`` or ``verified warn`` (from data or provenance),
``declared`` (an analyst's statement only) or ``not verified``.

Items are listed in catalogue order. They are not ranked: how much each
practice matters depends on the outcome, the data and the sample size.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from .findings import AuditResult, Basis, Status, STATUS_ORDER
from .mechanisms import MECHANISMS


def _status_for(result: AuditResult, types, checks) -> str:
    rel = [f for f in result.findings
           if f.leakage_type in types and f.check_id in checks and f.status not in (Status.SKIPPED, Status.ERROR)]
    verified = [f for f in rel if f.evidence_basis != Basis.DECLARATION]
    declared = [f for f in rel if f.evidence_basis == Basis.DECLARATION]
    if verified:
        worst = min((f.status for f in verified), key=lambda s: STATUS_ORDER.get(s, 9))
        partial = worst == Status.PASS and all(f.evidence.get("partially_verified") for f in verified if f.status == Status.PASS)
        return f"verified {worst}" + (" (partial)" if partial else "")
    if declared:
        worst = min((f.status for f in declared), key=lambda s: STATUS_ORDER.get(s, 9))
        return "declared: followed" if worst == Status.PASS else "declared: NOT followed"
    return "not verified"


def checklist(result: Optional[AuditResult] = None, include_supplementary: bool = True) -> pd.DataFrame:
    """The ICU-LEAK checklist, optionally pre-filled from an audit result.

    Columns: ``item``, ``family``, ``question``, ``verified_by`` (checks),
    ``least_evidence`` (the least input needed to verify it),
    ``probast_ai_domain``, ``audit`` (when a result is given) and empty
    ``answer`` and ``evidence`` columns to complete by hand.
    """
    rows = []
    for m in MECHANISMS.values():
        if m.id.startswith("S") and not include_supplementary:
            continue
        row = {
            "item": m.id, "family": m.family, "question": m.question, "verified_by": ", ".join(m.checks),
            "least_evidence": m.least_evidence, "probast_ai_domain": m.probast_ai_domain,
        }
        if result is not None:
            row["audit"] = _status_for(result, set(m.leakage_types), set(m.checks))
        row["answer"] = ""
        row["evidence"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def checklist_markdown(result: Optional[AuditResult] = None, include_supplementary: bool = True) -> str:
    """The checklist as a Markdown table."""
    df = checklist(result, include_supplementary)
    cols = ["item", "question", "verified_by", "least_evidence"] + (["audit"] if result is not None else []) + ["answer"]
    lines = ["| " + " | ".join(c.replace("_", " ").capitalize() for c in cols) + " |",
             "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]).replace("|", "\\|") for c in cols) + " |")
    return "\n".join(lines) + "\n"
