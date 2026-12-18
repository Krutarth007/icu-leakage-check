"""Build leakage-safe features from an HL7 FHIR R4 export and audit them.

FHIR resources carry two clocks: ``Observation.effective[x]`` (when the sample was taken) and
``Observation.issued`` (when the result was released), ``Condition.onset[x]`` and
``Condition.recordedDate``, ``Claim.billablePeriod`` and ``Claim.created``. The adapter turns a bulk
export (``.ndjson`` per resource type) or a Bundle into two-clock events. Without ``--source`` this
script writes and audits a small simulated export.

    python fhir_bulk_export.py --out fhir_audit
    python fhir_bulk_export.py --source /exports/2026-11-30/ --out fhir_audit

Encounter diagnoses without a ``recordedDate`` are treated as available at the end of the encounter,
and claims at their ``created`` time, so they cannot leak into a prediction made during the stay.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import icu_leakage_check as ilc
from icu_leakage_check.adapters import events_from_fhir, flatten_fhir, read_fhir


def write_simulated_export(folder: Path, n: int = 400, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    pat, enc, obs, cond = [], [], [], []
    for i in range(n):
        pid, eid = f"p{i}", f"e{i}"
        start = pd.Timestamp("2024-01-01T00:00:00Z") + pd.Timedelta(days=float(rng.uniform(0, 300)))
        sev = rng.normal()
        died = rng.random() < 1 / (1 + np.exp(-(-2.2 + 1.2 * sev)))
        end = start + pd.Timedelta(days=float(rng.uniform(2, 10)))
        p = {"resourceType": "Patient", "id": pid, "gender": str(rng.choice(["female", "male"]))}
        if died:
            p["deceasedDateTime"] = end.isoformat()
        pat.append(p)
        enc.append({"resourceType": "Encounter", "id": eid, "subject": {"reference": f"Patient/{pid}"},
                    "period": {"start": start.isoformat(), "end": end.isoformat()},
                    "hospitalization": {"dischargeDisposition": {"coding": [{"code": "exp" if died else "home"}]}}})
        for k, h in enumerate(np.sort(rng.uniform(0, (end - start).total_seconds() / 3600, 40))):
            eff = start + pd.Timedelta(hours=float(h))
            obs.append({"resourceType": "Observation", "id": f"hr{i}_{k}", "status": "final",
                        "subject": {"reference": f"Patient/{pid}"}, "encounter": {"reference": f"Encounter/{eid}"},
                        "code": {"coding": [{"system": "http://loinc.org", "code": "8867-4", "display": "Heart rate"}]},
                        "effectiveDateTime": eff.isoformat(),
                        "valueQuantity": {"value": round(float(85 + 9 * sev + rng.normal(0, 7)), 1), "unit": "/min"}})
        for k, h in enumerate(np.sort(rng.uniform(0, (end - start).total_seconds() / 3600, 12))):
            eff = start + pd.Timedelta(hours=float(h))
            late = died and h > 24
            obs.append({"resourceType": "Observation", "id": f"o{i}_{k}", "status": "final",
                        "subject": {"reference": f"Patient/{pid}"}, "encounter": {"reference": f"Encounter/{eid}"},
                        "code": {"coding": [{"system": "http://loinc.org", "code": "2524-7", "display": "Lactate"}]},
                        "effectiveDateTime": eff.isoformat(),
                        "issued": (eff + pd.Timedelta(hours=float(rng.uniform(1, 5)))).isoformat(),
                        "valueQuantity": {"value": round(float(np.exp(0.3 + 0.3 * sev + (0.7 if late else 0) + rng.normal(0, 0.2))), 2),
                                          "unit": "mmol/L"}})
        if died and rng.random() < 0.6:
            cond.append({"resourceType": "Condition", "id": f"c{i}", "subject": {"reference": f"Patient/{pid}"},
                         "encounter": {"reference": f"Encounter/{eid}"},
                         "category": [{"coding": [{"code": "encounter-diagnosis"}]}],
                         "code": {"coding": [{"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": "Z51.5"}]}})
    for name, rows in (("Patient", pat), ("Encounter", enc), ("Observation", obs), ("Condition", cond)):
        with open(folder / f"{name}.ndjson", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    return folder


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", help="Folder of .ndjson files, an .ndjson file or a Bundle .json")
    ap.add_argument("--hours", type=float, default=24.0, help="Prediction time after encounter start")
    ap.add_argument("--out", default="fhir_audit")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    source = Path(args.source) if args.source else write_simulated_export(out / "simulated_export")

    resources = read_fhir(source)
    tables = flatten_fhir(resources)
    events = events_from_fhir(resources)
    print(ilc.clock_manifest(events).to_string(index=False), "\n")

    enc = tables["encounter"]
    pat = tables["patient"]
    idx = pd.DataFrame({"entity_id": enc["encounter"], "index_time": enc["start_time"] + pd.Timedelta(hours=args.hours)})
    labs = [v for v in events["variable"].unique() if events.loc[events["variable"] == v, "source"].iloc[0].startswith("observation")]
    feats, prov = ilc.build_window_features(events, idx, window=pd.Timedelta(hours=args.hours), variables=labs,
                                            aggregations=("last", "min", "max", "mean", "count"), return_provenance=True)
    table = enc[["encounter", "patient", "start_time"]].merge(feats, left_on="encounter", right_index=True, how="left")
    table["index_time"] = idx["index_time"].to_numpy()
    # in-hospital death: the patient died before the encounter ended (one encounter per patient here)
    died = pat.set_index("patient")["deceased"].fillna(0)
    table["died"] = table["patient"].map(died).fillna(0).astype(int)
    table["split"] = ilc.group_split(table, "patient", test_size=0.2, valid_size=0.1, stratify="died")

    result = ilc.audit(table, "died", "split", dataset="fhir", patient_id="patient", encounter_id="encounter",
                       index_time="index_time", events=prov, split_strategy="patient",
                       exclude_columns=["start_time"])
    print(result.summary())
    result.to_card(str(out / "fhir_card.md"), title="Audit card: FHIR example")
    print(f"\nCard written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
