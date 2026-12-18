"""Read HL7 FHIR R4 resources into canonical two-clock events.

FHIR makes the two clocks explicit for results: ``Observation.effective[x]``
and ``DiagnosticReport.effective[x]`` are clinically relevant times and
``issued`` is when the version was made available to providers. Billing
resources (``Claim``, ``ExplanationOfBenefit``) are created after the
service, so their diagnoses are available at ``created``. Encounter
diagnoses without a ``recordedDate`` are given the end of their encounter as
availability time, the conservative choice.

Input can be a list of resource dicts, a Bundle, or paths to ``.ndjson``
(bulk export) and ``.json`` files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np
import pandas as pd

from .._time import as_datetime

SUPPORTED = (
    "Patient", "Encounter", "Observation", "DiagnosticReport", "Condition", "MedicationAdministration",
    "MedicationRequest", "Procedure", "Claim", "ExplanationOfBenefit",
)


def _ref(x: Optional[Dict[str, Any]]) -> Optional[str]:
    if not x or not isinstance(x, dict):
        return None
    r = x.get("reference")
    if not r:
        return None
    return str(r).split("/")[-1]


def _code(cc: Optional[Dict[str, Any]]):
    if not cc or not isinstance(cc, dict):
        return None, None, None
    codings = cc.get("coding") or []
    if codings:
        c0 = codings[0]
        return c0.get("code"), c0.get("system"), c0.get("display") or cc.get("text")
    return None, None, cc.get("text")


def _time(res: Dict[str, Any], prefix: str):
    """Start and end of a FHIR choice element such as effective[x] or performed[x]."""
    for k in (f"{prefix}DateTime", f"{prefix}Instant"):
        if res.get(k):
            return res[k], None
    p = res.get(f"{prefix}Period")
    if isinstance(p, dict):
        return p.get("start"), p.get("end")
    return None, None


def _value(obs: Dict[str, Any]):
    if "valueQuantity" in obs:
        return obs["valueQuantity"].get("value"), obs["valueQuantity"].get("unit"), None
    if "valueCodeableConcept" in obs:
        c, _, d = _code(obs["valueCodeableConcept"])
        return None, None, c or d
    for k in ("valueInteger", "valueBoolean", "valueString", "valueDateTime"):
        if k in obs:
            v = obs[k]
            if isinstance(v, bool):
                return float(v), None, None
            if isinstance(v, (int, float)):
                return float(v), None, None
            return None, None, str(v)
    return None, None, None


def read_fhir(source: Union[str, Path, Iterable]) -> List[Dict[str, Any]]:
    """Resources from paths (``.ndjson`` or ``.json``, a folder of them), a Bundle or a list of dicts."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        files = sorted(x for x in p.rglob("*") if x.suffix.lower() in (".ndjson", ".json")) if p.is_dir() else [p]
        out: List[Dict[str, Any]] = []
        for f in files:
            with open(f, "r", encoding="utf-8") as fh:
                if f.suffix.lower() == ".ndjson":
                    out.extend(json.loads(line) for line in fh if line.strip())
                else:
                    out.extend(read_fhir(json.load(fh)))
        return out
    if isinstance(source, dict):
        if source.get("resourceType") == "Bundle":
            return [e["resource"] for e in source.get("entry", []) if "resource" in e]
        return [source]
    out: List[Dict[str, Any]] = []
    for r in source:
        if isinstance(r, (str, Path)):
            out.extend(read_fhir(r))
        elif isinstance(r, dict) and r.get("resourceType") == "Bundle":
            out.extend(read_fhir(r))
        elif isinstance(r, dict):
            out.append(r)
    return out


def flatten_fhir(resources: Iterable[Dict[str, Any]]) -> Dict[str, pd.DataFrame]:
    """One table per resource type (lower case) with the columns of the ``fhir`` registry."""
    rows: Dict[str, List[Dict[str, Any]]] = {k.lower(): [] for k in SUPPORTED}
    for r in read_fhir(resources):
        rt = r.get("resourceType")
        if rt not in SUPPORTED:
            continue
        base = {"id": r.get("id"), "patient": _ref(r.get("subject") or r.get("patient")), "encounter": _ref(r.get("encounter") or r.get("context"))}
        if rt == "Patient":
            rows["patient"].append({
                "id": r.get("id"), "patient": r.get("id"), "organization": _ref(r.get("managingOrganization")),
                "deceased": float(bool(r.get("deceasedBoolean") or r.get("deceasedDateTime"))) if ("deceasedBoolean" in r or "deceasedDateTime" in r) else np.nan,
                "deceased_time": r.get("deceasedDateTime"), "birth_date": r.get("birthDate"), "gender": r.get("gender"),
            })
        elif rt == "Encounter":
            period = r.get("period") or {}
            disp, _, _ = _code((r.get("hospitalization") or {}).get("dischargeDisposition"))
            rows["encounter"].append({
                "id": r.get("id"), "patient": _ref(r.get("subject")), "encounter": r.get("id"),
                "organization": _ref(r.get("serviceProvider")), "start_time": period.get("start"),
                "end_time": period.get("end"), "discharge_disposition": disp,
                "class": (r.get("class") or {}).get("code") if isinstance(r.get("class"), dict) else None,
            })
        elif rt == "Observation":
            start, end = _time(r, "effective")
            code, system, text = _code(r.get("code"))
            comps = r.get("component") or []
            if comps:
                for c in comps:
                    cc, cs, ct = _code(c.get("code"))
                    v, unit, vt = _value(c)
                    rows["observation"].append(dict(base, code=cc, code_system=cs, code_text=ct, value=v, unit=unit,
                                                    value_text=vt, effective_time=start, effective_end=end,
                                                    issued=r.get("issued"), status=r.get("status")))
            else:
                v, unit, vt = _value(r)
                rows["observation"].append(dict(base, code=code, code_system=system, code_text=text, value=v, unit=unit,
                                                value_text=vt, effective_time=start, effective_end=end,
                                                issued=r.get("issued"), status=r.get("status")))
        elif rt == "DiagnosticReport":
            start, _ = _time(r, "effective")
            code, system, text = _code(r.get("code"))
            rows["diagnosticreport"].append(dict(base, code=code, code_system=system, code_text=text,
                                                 conclusion=r.get("conclusion"), effective_time=start,
                                                 issued=r.get("issued"), status=r.get("status")))
        elif rt == "Condition":
            onset, _ = _time(r, "onset")
            abate, _ = _time(r, "abatement")
            code, system, text = _code(r.get("code"))
            cats = [(_code(c)[0] or "") for c in (r.get("category") or [])]
            rows["condition"].append(dict(base, code=code, code_system=system, code_text=text,
                                          category=",".join(c for c in cats if c) or "unspecified", onset_time=onset,
                                          recorded_time=r.get("recordedDate"), abatement_time=abate))
        elif rt == "MedicationAdministration":
            start, end = _time(r, "effective")
            code, system, text = _code(r.get("medicationCodeableConcept"))
            dose = ((r.get("dosage") or {}).get("dose") or {}).get("value")
            rows["medicationadministration"].append(dict(base, code=code or _ref(r.get("medicationReference")),
                                                         code_system=system, code_text=text, dose=dose,
                                                         effective_time=start, effective_end=end))
        elif rt == "MedicationRequest":
            code, system, text = _code(r.get("medicationCodeableConcept"))
            rows["medicationrequest"].append(dict(base, code=code or _ref(r.get("medicationReference")),
                                                  code_system=system, code_text=text, authored_time=r.get("authoredOn")))
        elif rt == "Procedure":
            start, end = _time(r, "performed")
            code, system, text = _code(r.get("code"))
            rows["procedure"].append(dict(base, code=code, code_system=system, code_text=text,
                                          performed_time=start, performed_end=end))
        elif rt in ("Claim", "ExplanationOfBenefit"):
            bp = r.get("billablePeriod") or {}
            enc = None
            for item in r.get("item") or []:
                for e in item.get("encounter") or []:
                    enc = enc or _ref(e)
            diags = r.get("diagnosis") or []
            for d in diags or [{}]:
                code, system, text = _code(d.get("diagnosisCodeableConcept"))
                rows[rt.lower()].append(dict(base, encounter=base["encounter"] or enc, code=code, code_system=system,
                                             code_text=text, billable_start=bp.get("start"), billable_end=bp.get("end"),
                                             created=r.get("created")))
    out = {}
    for k, v in rows.items():
        df = pd.DataFrame(v)
        for c in df.columns:
            if c in _TIME_COLUMNS:
                df[c] = as_datetime(df[c], utc=True)
        out[k] = df
    return out


_TIME_COLUMNS = {
    "start_time", "end_time", "effective_time", "effective_end", "issued", "onset_time", "recorded_time",
    "abatement_time", "authored_time", "performed_time", "performed_end", "billable_start", "billable_end",
    "created", "deceased_time",
}


def events_from_fhir(source, level: str = "encounter") -> pd.DataFrame:
    """Canonical two-clock events from FHIR resources.

    ``level`` is ``"encounter"`` (events keyed by encounter; resources
    without an encounter reference are dropped) or ``"patient"``.
    """
    from ..events import assign_availability, events_from_table

    tables = source if isinstance(source, dict) and all(isinstance(v, pd.DataFrame) for v in source.values()) else flatten_fhir(read_fhir(source))
    ent = "encounter" if level == "encounter" else "patient"
    frames = []
    enc_end = None
    if "encounter" in tables and not tables["encounter"].empty:
        enc = tables["encounter"]
        enc_end = enc.set_index("encounter")["end_time"].to_dict() if level == "encounter" else None
    for name in ("observation", "diagnosticreport", "condition", "medicationadministration", "medicationrequest",
                 "procedure", "claim", "explanationofbenefit"):
        t = tables.get(name)
        if t is None or t.empty or ent not in t.columns:
            continue
        t = t[t[ent].notna()]
        if t.empty:
            continue
        if name == "condition" and enc_end:
            no_record = t["recorded_time"].isna() if "recorded_time" in t.columns else pd.Series(True, index=t.index)
            enc_dx = t["category"].fillna("").str.contains("encounter-diagnosis")
            late = no_record & enc_dx
            if late.any():
                ev_late = events_from_table(t[late], name, "fhir", entity_column=ent)
                ev_late = assign_availability(ev_late, np.ones(len(ev_late), bool), enc_end, basis="encounter_end")
                frames.append(ev_late)
            t = t[~late]
            if t.empty:
                continue
        ev = events_from_table(t, name, "fhir", entity_column=ent)
        frames.append(ev)
    if not frames:
        return pd.DataFrame(columns=["entity_id", "variable", "value", "event_time", "available_time", "end_time",
                                     "source", "hindsight", "availability_basis"])
    return pd.concat(frames, ignore_index=True)
