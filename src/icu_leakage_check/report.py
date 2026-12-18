"""Text, Markdown, HTML and audit-card renderings of an audit result."""

from __future__ import annotations

import html
import json
from typing import TYPE_CHECKING, List, Optional

from .findings import Basis, Severity, Status, STATUS_ORDER, _jsonable, verdict
from .taxonomy import FAMILIES, LEAKAGE_TYPES

if TYPE_CHECKING:  # pragma: no cover
    from .findings import AuditResult, Finding

_ICON = {Status.FAIL: "FAIL", Status.WARN: "WARN", Status.PASS: "PASS", Status.SKIPPED: "SKIP", Status.ERROR: "ERROR"}
_BASIS = {Basis.DATA: "data", Basis.PROVENANCE: "provenance", Basis.DECLARATION: "declared"}

CARD_DISCLAIMER = (
    "An audit card records what was checked and what could not be verified with the inputs supplied. "
    "Checks that did not run verified nothing. A card is not a certificate of clinical safety or of "
    "regulatory compliance."
)


def _sorted(findings: List["Finding"]) -> List["Finding"]:
    return sorted(findings, key=lambda f: (STATUS_ORDER.get(f.status, 9), -int(f.severity), f.check_id))


def _coverage_line(result: "AuditResult") -> str:
    cc = result.check_counts
    ran = sum(1 for c in result.checks if c.executed)
    return (f"Checks: {ran} of {len(result.checks)} ran ({cc.get('fail', 0)} fail, {cc.get('warn', 0)} warn, "
            f"{cc.get('pass', 0)} pass); {cc.get('skipped', 0)} not run; {cc.get('error', 0)} error")


def _rules_line(m) -> str:
    mod = " (modified: " + ", ".join(f"{k}={v}" for k, v in m.get("ruleset_overrides", {}).items()) + ")" if m.get("ruleset_modified") else ""
    return f"rule set {m.get('ruleset_version', '')} sha256:{str(m.get('ruleset_sha256', ''))[:12]}{mod}"


# ----------------------------------------------------------------------- text
def render_text(result: "AuditResult", max_affected: int = 8) -> str:
    m = result.metadata
    lines = [
        f"icu-leakage-check {m.get('version', '')}  |  dataset: {m.get('dataset') or 'generic'}  |  "
        f"rows: {m.get('rows')}  features: {m.get('features')}  |  evidence: {m.get('evidence_tier', '')}  |  {_rules_line(m)}",
        f"Verdict: {verdict(result)}",
        _coverage_line(result),
        "",
    ]
    for f in _sorted(result.findings):
        if f.status == Status.SKIPPED:
            continue
        sev = f.severity.name if f.status not in (Status.PASS, Status.ERROR) else ""
        basis = f"[{_BASIS.get(f.evidence_basis, f.evidence_basis)}]"
        lines.append(f"[{_ICON[f.status]}] {sev:<8} {f.check_id} {basis}: {f.message}")
        if f.affected and f.status in (Status.FAIL, Status.WARN):
            shown = ", ".join(f.affected[:max_affected])
            more = f" (+{len(f.affected) - max_affected} more)" if len(f.affected) > max_affected else ""
            lines.append(f"           affected: {shown}{more}")
        if f.recommendation and f.status in (Status.FAIL, Status.WARN):
            lines.append(f"           fix: {f.recommendation}")
    not_run = [c for c in result.checks if not c.executed]
    if not_run:
        lines.append("")
        lines.append("Not verified:")
        for c in not_run:
            reason = c.error or ("; ".join(c.missing_inputs) if c.missing_inputs else "not run")
            lines.append(f"  - {c.check_id} ({', '.join(c.covers)}): {reason}")
    return "\n".join(lines)


# ------------------------------------------------------------------- markdown
def _md_escape(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def render_markdown(result: "AuditResult") -> str:
    m = result.metadata
    out = [
        "# Leakage audit report",
        "",
        f"**Verdict:** {verdict(result)}",
        "",
        f"- Package: icu-leakage-check {m.get('version', '')}; {_rules_line(m)}",
        f"- Created (UTC): {m.get('created_utc', '')}",
        f"- Dataset: {m.get('dataset') or 'generic'}"
        + (f" (registry {m.get('dataset_verification')}, sha256:{str(m.get('registry_sha256', ''))[:12]})" if m.get("dataset") else ""),
        f"- Rows: {m.get('rows')}; features: {m.get('features')}; label: {m.get('label')}",
        f"- Split strategy: {m.get('split_strategy') or 'not stated'}; mode: {m.get('mode')}; evidence tier: {m.get('evidence_tier')}",
        f"- {_coverage_line(result)}",
        "",
    ]
    if m.get("splits"):
        out += ["| Split | Rows | Prevalence |", "|---|---|---|"]
        for s, e in m["splits"].items():
            out.append(f"| {s} | {e.get('rows')} | {e.get('prevalence', '')} |")
        out.append("")
    out += ["## Findings", "", "| Status | Severity | Basis | Check | Leakage type | Finding | Affected |",
            "|---|---|---|---|---|---|---|"]
    for f in _sorted(result.findings):
        if f.status == Status.SKIPPED:
            continue
        aff = ", ".join(f.affected[:6]) + (" ..." if len(f.affected) > 6 else "")
        out.append(
            f"| {_ICON[f.status]} | {f.severity.name.lower() if f.status not in (Status.PASS, Status.ERROR) else ''} | "
            f"{_BASIS.get(f.evidence_basis, f.evidence_basis)} | {f.check_id} | {f.leakage_type} | {_md_escape(f.message)} | {_md_escape(aff)} |"
        )
    recs = [f for f in _sorted(result.findings) if f.status in (Status.FAIL, Status.WARN) and f.recommendation]
    if recs:
        out += ["", "## Recommended fixes", ""]
        for f in recs:
            out.append(f"- **{f.check_id} ({f.leakage_type})**: {f.recommendation}")
    if result.checks:
        out += ["", "## Coverage", "", "| Check | Family | Covers | Basis | Ran | Status | Missing inputs |", "|---|---|---|---|---|---|---|"]
        for c in result.checks:
            out.append(f"| {c.check_id} | {c.family} | {', '.join(c.covers)} | {c.basis} | {'yes' if c.executed else 'no'} | "
                       f"{c.status} | {_md_escape(c.error or '; '.join(c.missing_inputs))} |")
    out.append("")
    return "\n".join(out)


# ----------------------------------------------------------------------- card
def render_card(result: "AuditResult", title: Optional[str] = None, fmt: str = "markdown") -> str:
    """One-page audit card: inputs, verdict, coverage by leakage type and what was not verified."""
    m = result.metadata
    tc = result.type_coverage() if result.checks else None
    title = title or "Leakage audit card"
    if fmt == "html":
        return render_html(result, standalone=True, card=True, title=title)
    if fmt != "markdown":
        raise ValueError("fmt must be 'markdown' or 'html'")
    lines = [
        f"# {title}",
        "",
        f"- **Verdict:** {verdict(result)}",
        f"- **Evidence tier:** {m.get('evidence_tier')} (mode: {m.get('mode')})",
        f"- **Data:** {m.get('rows')} rows, {m.get('features')} features, label '{m.get('label')}', "
        f"split strategy {m.get('split_strategy') or 'not stated'}, dataset {m.get('dataset') or 'generic'}",
        f"- **Software:** icu-leakage-check {m.get('version')}, {_rules_line(m)}",
        f"- **{_coverage_line(result)}**",
        "",
        "## Checks",
        "",
        "| Check | Covers | Basis | Status |",
        "|---|---|---|---|",
    ]
    for c in result.checks:
        st = c.status if c.executed or c.status == Status.ERROR else "not run"
        lines.append(f"| {c.check_id} | {', '.join(c.covers)} | {c.basis} | {st} |")
    if tc is not None:
        lines += ["", "## Leakage types", "", "| Family | Leakage type | Verification | Status |", "|---|---|---|---|"]
        tc = tc.assign(_f=tc["family"].map({f: i for i, f in enumerate(FAMILIES)})).sort_values(["_f", "leakage_type"])
        for _, r in tc.iterrows():
            lines.append(f"| {r['family']} | {r['leakage_type']} | {r['verification']} | {r['status']} |")
    problems = [f for f in _sorted(result.findings) if f.status in (Status.FAIL, Status.WARN)]
    if problems:
        lines += ["", "## Findings to resolve", ""]
        for f in problems:
            lines.append(f"- **{_ICON[f.status]} {f.severity.name.lower()}** {f.check_id} ({f.leakage_type}, "
                         f"{_BASIS.get(f.evidence_basis, f.evidence_basis)}): {f.message}")
    not_run = [c for c in result.checks if not c.executed]
    if not_run:
        lines += ["", "## Not verified", ""]
        for c in not_run:
            lines.append(f"- {c.check_id}: {c.error or '; '.join(c.missing_inputs) or 'not run'}")
    lines += ["", f"_{CARD_DISCLAIMER}_", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------- html
_CSS = """
:root{--bg:#ffffff;--fg:#1d2433;--muted:#5b6475;--line:#e3e6ec;--card:#f7f8fa;
--fail:#b42318;--failbg:#fde8e7;--warn:#8a5a00;--warnbg:#fff3d6;--pass:#1a7f37;--passbg:#e6f4ea;--skip:#5b6475;--skipbg:#eef0f3;--err:#6d28d9;--errbg:#efe7fd}
@media (prefers-color-scheme: dark){:root{--bg:#12151b;--fg:#e6e9ef;--muted:#9aa3b2;--line:#2a303b;--card:#1a1f27;
--fail:#ff8a80;--failbg:#3a1714;--warn:#ffd27a;--warnbg:#3a2c0d;--pass:#7ee2a0;--passbg:#12301d;--skip:#a9b1bf;--skipbg:#232934;--err:#c4b5fd;--errbg:#2a2140}}
.ilc{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:var(--fg);background:var(--bg);line-height:1.45;max-width:1100px;margin:0 auto;padding:16px}
.ilc h1{font-size:1.5rem;margin:0 0 4px}.ilc h2{font-size:1.15rem;margin:28px 0 8px}
.ilc .meta{color:var(--muted);font-size:.9rem}
.ilc .verdict{font-size:1.1rem;font-weight:600;margin:14px 0;padding:10px 14px;border-radius:8px;background:var(--card);border:1px solid var(--line)}
.ilc .tiles{display:flex;gap:10px;flex-wrap:wrap;margin:10px 0}
.ilc .tile{flex:1 1 120px;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.ilc .tile b{display:block;font-size:1.4rem}
.ilc table{border-collapse:collapse;width:100%;font-size:.9rem}
.ilc th,.ilc td{border-bottom:1px solid var(--line);padding:8px 6px;text-align:left;vertical-align:top}
.ilc th{color:var(--muted);font-weight:600}
.ilc .chip{display:inline-block;padding:1px 8px;border-radius:999px;font-size:.78rem;font-weight:600;white-space:nowrap}
.ilc .fail{color:var(--fail);background:var(--failbg)}.ilc .warn{color:var(--warn);background:var(--warnbg)}
.ilc .pass{color:var(--pass);background:var(--passbg)}.ilc .skipped{color:var(--skip);background:var(--skipbg)}
.ilc .error{color:var(--err);background:var(--errbg)}
.ilc details{margin-top:6px}.ilc summary{cursor:pointer;color:var(--muted)}
.ilc pre{white-space:pre-wrap;word-break:break-word;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px;font-size:.8rem;max-height:320px;overflow:auto}
.ilc .fix{color:var(--muted);font-size:.85rem;margin-top:4px}
.ilc .wrap{overflow-x:auto}
"""


def _e(s) -> str:
    return html.escape(str(s))


def render_html(result: "AuditResult", standalone: bool = True, card: bool = False, title: Optional[str] = None) -> str:
    m = result.metadata
    cc = result.check_counts
    rows = []
    for f in _sorted(result.findings):
        if f.status == Status.SKIPPED:
            continue
        if card and f.status == Status.PASS:
            continue
        lt = LEAKAGE_TYPES.get(f.leakage_type)
        lt_name = lt.name if lt else f.leakage_type
        sev = f.severity.name.lower() if f.status not in (Status.PASS, Status.ERROR) else ""
        aff = ""
        if f.affected:
            aff = _e(", ".join(f.affected[:12])) + (f" <span class='meta'>(+{len(f.affected) - 12} more)</span>" if len(f.affected) > 12 else "")
        ev = json.dumps(_jsonable(f.evidence), indent=2, default=str)
        fix = f"<div class='fix'>Fix: {_e(f.recommendation)}</div>" if f.recommendation else ""
        rows.append(
            f"<tr><td><span class='chip {f.status}'>{_ICON[f.status]}</span></td>"
            f"<td>{_e(sev)}</td><td>{_e(_BASIS.get(f.evidence_basis, f.evidence_basis))}</td>"
            f"<td><b>{_e(f.title)}</b><div class='meta'>{_e(f.check_id)} · {_e(lt_name)}</div></td>"
            f"<td>{_e(f.message)}{fix}<details><summary>Evidence</summary><pre>{_e(ev)}</pre></details></td>"
            f"<td>{aff}</td></tr>"
        )
    cov_rows = "".join(
        f"<tr><td>{_e(c.check_id)}</td><td>{_e(c.family)}</td><td>{_e(', '.join(c.covers))}</td><td>{_e(c.basis)}</td>"
        f"<td><span class='chip {c.status}'>{_e(_ICON.get(c.status, c.status))}</span></td>"
        f"<td>{_e(c.error or '; '.join(c.missing_inputs))}</td></tr>"
        for c in result.checks
    )
    type_rows = ""
    if result.checks:
        tc = result.type_coverage()
        type_rows = "".join(
            f"<tr><td>{_e(r['family'])}</td><td>{_e(r['leakage_type'])}</td><td>{_e(r['verification'])}</td>"
            f"<td><span class='chip {r['status']}'>{_e(_ICON.get(r['status'], r['status']))}</span></td></tr>"
            for _, r in tc.iterrows()
        )
    split_rows = "".join(
        f"<tr><td>{_e(s)}</td><td>{_e(e.get('rows'))}</td><td>{_e(e.get('prevalence', ''))}</td></tr>"
        for s, e in (m.get("splits") or {}).items()
    )
    heading = title or ("Leakage audit card" if card else "Leakage audit report")
    body = f"""
<div class="ilc">
<h1>{_e(heading)}</h1>
<div class="meta">icu-leakage-check {_e(m.get('version', ''))} · {_e(_rules_line(m))} · {_e(m.get('created_utc', ''))} · dataset: {_e(m.get('dataset') or 'generic')}
 · rows: {_e(m.get('rows'))} · features: {_e(m.get('features'))} · label: {_e(m.get('label'))} · split strategy: {_e(m.get('split_strategy') or 'not stated')}
 · mode: {_e(m.get('mode'))} · evidence tier: {_e(m.get('evidence_tier'))}</div>
<div class="verdict">{_e(verdict(result))}</div>
<div class="tiles">
 <div class="tile"><span class="chip fail">FAIL</span><b>{cc.get('fail', 0)}</b></div>
 <div class="tile"><span class="chip warn">WARN</span><b>{cc.get('warn', 0)}</b></div>
 <div class="tile"><span class="chip pass">PASS</span><b>{cc.get('pass', 0)}</b></div>
 <div class="tile"><span class="chip skipped">NOT RUN</span><b>{cc.get('skipped', 0)}</b></div>
 <div class="tile"><span class="chip error">ERROR</span><b>{cc.get('error', 0)}</b></div>
</div>
<div class="meta">Tiles count checks. {_e(_coverage_line(result))}.</div>
{"<h2>Splits</h2><div class='wrap'><table><tr><th>Split</th><th>Rows</th><th>Prevalence</th></tr>" + split_rows + "</table></div>" if split_rows else ""}
<h2>{'Findings to resolve' if card else 'Findings'}</h2>
<div class="wrap"><table>
<tr><th>Status</th><th>Severity</th><th>Basis</th><th>Check</th><th>Finding</th><th>Affected</th></tr>
{''.join(rows) or "<tr><td colspan='6'>None</td></tr>"}
</table></div>
{"<h2>Leakage types</h2><div class='wrap'><table><tr><th>Family</th><th>Leakage type</th><th>Verification</th><th>Status</th></tr>" + type_rows + "</table></div>" if type_rows else ""}
{"<h2>Coverage</h2><div class='wrap'><table><tr><th>Check</th><th>Family</th><th>Covers</th><th>Basis</th><th>Status</th><th>Missing inputs or error</th></tr>" + cov_rows + "</table></div>" if cov_rows else ""}
<p class="meta">{_e(CARD_DISCLAIMER)}</p>
</div>"""
    if not standalone:
        return f"<style>{_CSS}</style>{body}"
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{_e(heading)}</title><style>body{{margin:0;background:var(--bg)}}{_CSS}</style></head>"
        f"<body>{body}</body></html>"
    )
