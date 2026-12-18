"""Result objects returned by checks and audits.

Every finding records three things a reader needs to weigh it:

* ``status``: ``fail`` (leakage found), ``warn`` (needs a human decision),
  ``pass`` (the check ran and found nothing), ``skipped`` (inputs missing) or
  ``error`` (the check could not run on the inputs given).
* ``severity``: ``info`` to ``critical``.
* ``evidence_basis``: what the finding rests on. ``data`` means the feature
  table itself (identifiers, values, names, splits); ``provenance`` means
  inputs that document how features were built (event provenance, source
  mapping, fitted pipeline, scores, tuning or selection logs, outcome and
  eligibility times); ``declaration`` means an analyst's statement that the
  audit records but cannot verify.

An :class:`AuditResult` also keeps one :class:`CheckRecord` per check, so a
report can always say which checks ran, which were skipped and why, and which
leakage types were verified from data, only declared, or not verified at all.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd


class Severity(IntEnum):
    INFO = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    @classmethod
    def parse(cls, value: Union[str, int, "Severity"]) -> "Severity":
        if isinstance(value, Severity):
            return value
        if isinstance(value, (int, np.integer)):
            return cls(int(value))
        try:
            return cls[str(value).strip().upper()]
        except KeyError as exc:
            raise ValueError(
                f"Unknown severity {value!r}; use one of {[s.name.lower() for s in cls]}"
            ) from exc


class Status:
    FAIL = "fail"
    WARN = "warn"
    PASS = "pass"
    SKIPPED = "skipped"
    ERROR = "error"


class Basis:
    DATA = "data"
    PROVENANCE = "provenance"
    DECLARATION = "declaration"


BASIS_ORDER = {Basis.DATA: 0, Basis.PROVENANCE: 1, Basis.DECLARATION: 2}
STATUS_ORDER = {Status.FAIL: 0, Status.WARN: 1, Status.ERROR: 2, Status.PASS: 3, Status.SKIPPED: 4}


class LeakageError(AssertionError):
    """Raised by :meth:`AuditResult.raise_for_problems` when leakage is found."""

    def __init__(self, message: str, result: "AuditResult"):
        super().__init__(message)
        self.result = result


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, Severity):
        return value.name.lower()
    return value


@dataclass
class Finding:
    """Outcome of one check, or of one leakage type within a check."""

    check_id: str
    leakage_type: str
    title: str
    status: str
    severity: Severity
    message: str
    evidence: Dict[str, Any] = field(default_factory=dict)
    affected: List[str] = field(default_factory=list)
    recommendation: str = ""
    evidence_basis: str = Basis.DATA

    @property
    def is_problem(self) -> bool:
        return self.status in (Status.FAIL, Status.WARN)

    @property
    def is_verified(self) -> bool:
        """True when the finding rests on data or provenance rather than a declaration."""
        return self.evidence_basis in (Basis.DATA, Basis.PROVENANCE)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.name.lower()
        d["evidence"] = _jsonable(self.evidence)
        d["affected"] = [str(a) for a in self.affected]
        return d


@dataclass
class CheckRecord:
    """What happened to one check in an audit."""

    check_id: str
    title: str
    family: str
    covers: List[str]
    required_inputs: List[str]
    basis: str
    executed: bool
    status: str
    missing_inputs: List[str] = field(default_factory=list)
    error: str = ""
    n_findings: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AuditResult:
    findings: List[Finding]
    metadata: Dict[str, Any] = field(default_factory=dict)
    checks: List[CheckRecord] = field(default_factory=list)

    # ----------------------------------------------------------------- queries
    def problems(
        self,
        min_severity: Union[str, Severity] = "info",
        basis: Optional[Union[str, Sequence[str]]] = None,
    ) -> List[Finding]:
        """Fail and warn findings at or above ``min_severity``.

        ``basis`` restricts to findings resting on ``"data"``, ``"provenance"`` or
        ``"declaration"`` (a string or a list); ``"verified"`` means data or provenance.
        """
        threshold = Severity.parse(min_severity)
        allowed = _basis_filter(basis)
        return [
            f for f in self.findings
            if f.is_problem and f.severity >= threshold and (allowed is None or f.evidence_basis in allowed)
        ]

    def has_problems(self, min_severity: Union[str, Severity] = "high", basis=None) -> bool:
        return len(self.problems(min_severity, basis)) > 0

    def exit_code(self, fail_on: Union[str, Severity] = "high", basis=None) -> int:
        return 1 if self.has_problems(fail_on, basis) else 0

    def raise_for_problems(self, min_severity: Union[str, Severity] = "high", basis=None) -> "AuditResult":
        """Raise :class:`LeakageError` when problems at or above ``min_severity`` exist.

        Useful in tests and continuous integration::

            audit(df, "y", "split", patient_id="pid").raise_for_problems("high")
        """
        probs = self.problems(min_severity, basis)
        if probs:
            lines = [f"{f.check_id} [{f.leakage_type}, {f.severity.name.lower()}]: {f.message}" for f in probs]
            raise LeakageError(f"{len(probs)} leakage finding(s):\n" + "\n".join(lines), self)
        return self

    def by_check(self, check_id: str) -> List[Finding]:
        return [f for f in self.findings if f.check_id == check_id]

    def by_type(self, leakage_type: str) -> List[Finding]:
        return [f for f in self.findings if f.leakage_type == leakage_type]

    def leaky_features(self, min_severity: Union[str, Severity] = "high", basis=None) -> List[str]:
        """Features named in problem findings at or above ``min_severity``."""
        names: List[str] = []
        for f in self.problems(min_severity, basis):
            if f.evidence.get("affected_kind", "feature") == "feature":
                for a in f.affected:
                    if a not in names:
                        names.append(a)
        return names

    @property
    def counts(self) -> Dict[str, int]:
        """Number of findings by status (a check can return several findings)."""
        out = {s: 0 for s in (Status.FAIL, Status.WARN, Status.PASS, Status.SKIPPED, Status.ERROR)}
        for f in self.findings:
            out[f.status] = out.get(f.status, 0) + 1
        return out

    @property
    def check_counts(self) -> Dict[str, int]:
        """Number of checks by their overall status (worst finding of each check)."""
        out = {s: 0 for s in (Status.FAIL, Status.WARN, Status.PASS, Status.SKIPPED, Status.ERROR)}
        for c in self.checks:
            out[c.status] = out.get(c.status, 0) + 1
        return out

    @property
    def worst_severity(self) -> Optional[Severity]:
        problems = self.problems("info")
        if not problems:
            return None
        return max(f.severity for f in problems)

    @property
    def evidence_tier(self) -> str:
        return str(self.metadata.get("evidence_tier", ""))

    # --------------------------------------------------------------- coverage
    def coverage(self) -> pd.DataFrame:
        """One row per check: whether it ran, its overall status and what it needed.

        Use this to state exactly which checks a clean result rests on. A check
        that was skipped verified nothing, and a pass from a check that ran on
        only part of the inputs is marked in its findings' evidence.
        """
        rows = []
        for c in self.checks:
            rows.append({
                "check_id": c.check_id,
                "family": c.family,
                "covers": ", ".join(c.covers),
                "basis": c.basis,
                "executed": c.executed,
                "status": c.status,
                "findings": c.n_findings,
                "missing_inputs": "; ".join(c.missing_inputs),
                "error": c.error,
            })
        return pd.DataFrame(rows, columns=["check_id", "family", "covers", "basis", "executed", "status",
                                           "findings", "missing_inputs", "error"])

    def type_coverage(self) -> pd.DataFrame:
        """One row per leakage type: verified from data or provenance, declared only, or not verified.

        ``verification`` is ``verified`` when at least one check covering the
        type ran on data or provenance (pass, warn or fail), ``partial`` when
        the only verifying finding reports that part of its inputs could not be
        checked (for example events without an availability clock),
        ``declared`` when only an analyst's declaration addresses it, and
        ``not verified`` otherwise.
        """
        from .taxonomy import LEAKAGE_TYPES

        rows = []
        by_check: Dict[str, List[Finding]] = {}
        for f in self.findings:
            by_check.setdefault(f.check_id, []).append(f)
        for code, lt in LEAKAGE_TYPES.items():
            fs = [f for f in self.findings if f.leakage_type == code and f.status != Status.SKIPPED]
            # A check that covers this type, ran cleanly and raised nothing for it verified it too.
            for c in self.checks:
                if code not in c.covers or not c.executed or c.status != Status.PASS:
                    continue
                own = by_check.get(c.check_id, [])
                if any(f.leakage_type == code for f in own):
                    continue
                passes = [f for f in own if f.status == Status.PASS]
                if passes:
                    proxy = passes[0]
                    fs.append(Finding(c.check_id, code, proxy.title, Status.PASS, Severity.INFO, proxy.message,
                                      evidence=dict(proxy.evidence), evidence_basis=proxy.evidence_basis))
            verified = [f for f in fs if f.is_verified and f.status in (Status.PASS, Status.WARN, Status.FAIL)]
            declared = [f for f in fs if f.evidence_basis == Basis.DECLARATION and f.status in (Status.PASS, Status.WARN, Status.FAIL)]
            partial = any(f.evidence.get("partially_verified") for f in verified)
            full = any(not f.evidence.get("partially_verified") for f in verified)
            if verified and (full or not partial):
                verification = "verified"
            elif verified:
                verification = "partial"
            elif declared:
                verification = "declared"
            else:
                verification = "not verified"
            worst = None
            for f in fs:
                if worst is None or STATUS_ORDER.get(f.status, 9) < STATUS_ORDER.get(worst, 9):
                    worst = f.status
            checks = sorted({f.check_id for f in fs})
            covering = sorted({c.check_id for c in self.checks if code in c.covers})
            rows.append({
                "leakage_type": code,
                "family": lt.family,
                "verification": verification,
                "status": worst or Status.SKIPPED,
                "checks_run": ", ".join(checks),
                "checks_available": ", ".join(covering),
            })
        return pd.DataFrame(rows)

    # ----------------------------------------------------------------- exports
    def to_frame(self) -> pd.DataFrame:
        rows = []
        for f in self.findings:
            rows.append(
                {
                    "check_id": f.check_id,
                    "leakage_type": f.leakage_type,
                    "title": f.title,
                    "status": f.status,
                    "severity": f.severity.name.lower(),
                    "evidence_basis": f.evidence_basis,
                    "n_affected": len(f.affected),
                    "affected": ", ".join(str(a) for a in f.affected[:20]),
                    "message": f.message,
                    "recommendation": f.recommendation,
                }
            )
        df = pd.DataFrame(rows)
        if not df.empty:
            df["_s"] = df["status"].map(STATUS_ORDER)
            df["_v"] = df["severity"].map(lambda s: -Severity.parse(s))
            df = df.sort_values(["_s", "_v", "check_id"]).drop(columns=["_s", "_v"])
            df = df.reset_index(drop=True)
        return df

    def to_dict(self) -> Dict[str, Any]:
        worst = self.worst_severity
        return {
            "metadata": _jsonable(self.metadata),
            "summary": {
                "verdict": verdict(self),
                "evidence_tier": self.evidence_tier,
                "finding_counts": self.counts,
                "check_counts": self.check_counts,
                "worst_severity": worst.name.lower() if worst is not None else None,
            },
            "checks": [c.to_dict() for c in self.checks],
            "type_coverage": self.type_coverage().to_dict(orient="records") if self.checks else [],
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_json(self, path: Optional[str] = None, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(), indent=indent, default=str)
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def to_markdown(self, path: Optional[str] = None) -> str:
        from .report import render_markdown

        return _write(render_markdown(self), path)

    def to_html(self, path: Optional[str] = None) -> str:
        from .report import render_html

        return _write(render_html(self), path)

    def to_card(self, path: Optional[str] = None, title: Optional[str] = None, fmt: str = "markdown") -> str:
        """One-page audit card: what was checked, what passed, what was not verified."""
        from .report import render_card

        return _write(render_card(self, title=title, fmt=fmt), path)

    def verdict(self) -> str:
        """One-line verdict that separates verified findings from declared ones."""
        return verdict(self)

    def summary(self) -> str:
        from .report import render_text

        return render_text(self)

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.summary()

    def _repr_html_(self) -> str:  # pragma: no cover - notebook display
        from .report import render_html

        return render_html(self, standalone=False)


def _write(text: str, path: Optional[str]) -> str:
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text


def _basis_filter(basis) -> Optional[set]:
    if basis is None:
        return None
    if isinstance(basis, str):
        basis = [basis]
    out = set()
    for b in basis:
        if b == "verified":
            out |= {Basis.DATA, Basis.PROVENANCE}
        else:
            out.add(b)
    return out


def verdict(result: AuditResult) -> str:
    """Overall verdict, separating verified detections from declared practices."""
    verified_high = [f for f in result.problems("high", basis="verified") if f.status == Status.FAIL]
    if verified_high:
        return "Leakage detected"
    if result.problems("info"):
        if not result.problems("info", basis="verified"):
            return "Review needed (declared practices only)"
        return "Review needed"
    if any(c.status == Status.ERROR for c in result.checks):
        return "Incomplete: some checks raised errors"
    return "No leakage detected by the checks that ran"


def merge_results(results: Iterable[AuditResult], labels: Optional[List[str]] = None) -> pd.DataFrame:
    """Stack several audit results into one long table, for comparing pipelines."""
    frames = []
    for i, r in enumerate(results):
        df = r.to_frame()
        df.insert(0, "pipeline", labels[i] if labels else i)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
