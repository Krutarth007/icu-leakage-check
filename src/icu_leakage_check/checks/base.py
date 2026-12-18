"""Base class and registry for checks."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Type

from ..context import AuditContext
from ..findings import Basis, CheckRecord, Finding, Severity, Status, STATUS_ORDER
from ..rules import threshold
from ..taxonomy import get_leakage_type

CHECK_REGISTRY: Dict[str, Type["Check"]] = {}


def register(cls: Type["Check"]) -> Type["Check"]:
    CHECK_REGISTRY[cls.check_id] = cls
    return cls


class Check:
    """A single, independent leakage test.

    Subclasses set ``check_id``, ``leakage_type``, ``title``, ``family``,
    ``covers`` (the leakage types the check can verify), ``basis`` (the
    evidence its findings rest on: ``data``, ``provenance`` or
    ``declaration``) and ``inputs`` (what it needs, in words). They
    implement :meth:`missing_inputs` and :meth:`run`.
    """

    check_id: str = ""
    leakage_type: str = ""
    title: str = ""
    description: str = ""
    family: str = ""
    covers: Tuple[str, ...] = ()
    basis: str = Basis.DATA
    inputs: Tuple[str, ...] = ()

    def __init__(self, **options):
        self.options = options

    def opt(self, ctx: AuditContext, name: str, default=None):
        key = f"{self.check_id}.{name}"
        if key in ctx.options:
            return ctx.options[key]
        if name in self.options:
            return self.options[name]
        return threshold(ctx.options, self.check_id, name, default, version=getattr(ctx, "ruleset", None))

    # ----------------------------------------------------------------- hooks
    def missing_inputs(self, ctx: AuditContext) -> List[str]:
        return []

    def run(self, ctx: AuditContext) -> List[Finding]:  # pragma: no cover - abstract
        raise NotImplementedError

    # --------------------------------------------------------------- helpers
    def finding(
        self,
        status: str,
        severity: Severity,
        message: str,
        evidence: Optional[dict] = None,
        affected: Sequence = (),
        recommendation: Optional[str] = None,
        leakage_type: Optional[str] = None,
        title: Optional[str] = None,
        basis: Optional[str] = None,
    ) -> Finding:
        lt = leakage_type or self.leakage_type
        rec = recommendation if recommendation is not None else get_leakage_type(lt).remedy
        return Finding(
            check_id=self.check_id,
            leakage_type=lt,
            title=title or self.title,
            status=status,
            severity=severity,
            message=message,
            evidence=evidence or {},
            affected=[str(a) for a in affected],
            recommendation=rec if status in (Status.FAIL, Status.WARN) else "",
            evidence_basis=basis or self.basis,
        )

    def passed(self, message: str, evidence: Optional[dict] = None, leakage_type: Optional[str] = None,
               basis: Optional[str] = None) -> Finding:
        return self.finding(Status.PASS, Severity.INFO, message, evidence, leakage_type=leakage_type, basis=basis)

    def skipped(self, reasons: List[str]) -> Finding:
        return self.finding(
            Status.SKIPPED,
            Severity.INFO,
            "Not run: " + "; ".join(reasons),
            evidence={"missing_inputs": reasons},
        )

    def record(self, ctx: AuditContext, findings: List[Finding], missing: List[str], error: str = "") -> CheckRecord:
        statuses = [f.status for f in findings] or [Status.SKIPPED]
        overall = min(statuses, key=lambda s: STATUS_ORDER.get(s, 9))
        executed = overall != Status.SKIPPED and not error
        return CheckRecord(
            check_id=self.check_id,
            title=self.title,
            family=self.family,
            covers=list(self.covers or (self.leakage_type,)),
            required_inputs=list(self.inputs),
            basis=self.basis,
            executed=executed,
            status=Status.ERROR if error else overall,
            missing_inputs=list(missing),
            error=error,
            n_findings=len(findings),
        )

    def execute(self, ctx: AuditContext) -> List[Finding]:
        """Run the check and return its findings (see :meth:`execute_with_record`)."""
        return self.execute_with_record(ctx)[0]

    def execute_with_record(self, ctx: AuditContext) -> Tuple[List[Finding], CheckRecord]:
        missing = self.missing_inputs(ctx)
        if missing:
            fs = [self.skipped(missing)]
            return fs, self.record(ctx, fs, missing)
        try:
            fs = self.run(ctx)
        except Exception as exc:  # keep the audit going and report the failure as an error, not a skip
            fs = [
                self.finding(
                    Status.ERROR,
                    Severity.INFO,
                    f"Check raised {type(exc).__name__}: {exc}",
                    evidence={"error": repr(exc)},
                )
            ]
            return fs, self.record(ctx, fs, [], error=f"{type(exc).__name__}: {exc}")
        skipped_reasons = [r for f in fs if f.status == Status.SKIPPED for r in f.evidence.get("missing_inputs", [])]
        return fs, self.record(ctx, fs, skipped_reasons)


def need(condition: bool, reason: str, out: List[str]) -> None:
    if not condition:
        out.append(reason)


def top_items(d: dict, n: int = 25) -> dict:
    items = sorted(d.items(), key=lambda kv: -kv[1] if isinstance(kv[1], (int, float)) else 0)
    return dict(items[:n])


def fraction(n: int, d: int) -> float:
    return float(n) / float(d) if d else 0.0


def pairs(names: Sequence[str]) -> List[Tuple[str, str]]:
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            out.append((a, b))
    return out
