"""MEDS and FHIR adapters, mechanism scoring, checklist, injection suite and the new CLI commands."""

import json

import numpy as np
import pandas as pd
import pytest

from icu_leakage_check import audit
from icu_leakage_check.adapters import (
    events_from_fhir,
    events_from_meds,
    flatten_fhir,
    meds_task_table,
    read_meds_data,
    read_meds_labels,
    read_meds_splits,
)
from icu_leakage_check.checklist import checklist, checklist_markdown
from icu_leakage_check.cli import main
from icu_leakage_check.findings import Status
from icu_leakage_check.mechanisms import MECHANISMS, detection, false_alarms, mechanism_table


@pytest.fixture
def meds_root(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(0)
    t0 = pd.Timestamp("2150-01-01")
    rows, labels = [], []
    for s in range(60):
        rows.append({"subject_id": s, "time": pd.NaT, "code": "GENDER//F", "numeric_value": np.nan})
        for h in rng.uniform(0, 72, 8):
            rows.append({"subject_id": s, "time": t0 + pd.Timedelta(seconds=round(float(h) * 3600)), "code": "LAB//lactate",
                         "numeric_value": float(rng.normal(2, 0.5))})
        labels.append({"subject_id": s, "prediction_time": t0 + pd.Timedelta(hours=24), "boolean_value": bool(s % 3 == 0)})
    data = pd.DataFrame(rows)
    split = {s: ("train" if s < 40 else "tuning" if s < 48 else "held_out") for s in range(60)}
    for sp in ("train", "tuning", "held_out"):
        (tmp_path / "data" / sp).mkdir(parents=True)
        part = data[data["subject_id"].map(split) == sp]
        part.to_parquet(tmp_path / "data" / sp / "0.parquet", index=False)
    (tmp_path / "metadata").mkdir()
    pd.DataFrame({"subject_id": list(split), "split": list(split.values())}).to_parquet(tmp_path / "metadata" / "subject_splits.parquet")
    (tmp_path / "labels").mkdir()
    pd.DataFrame(labels).to_parquet(tmp_path / "labels" / "0.parquet")
    return tmp_path


def test_meds_reader_and_task_audit(meds_root):
    data = read_meds_data(meds_root)
    assert set(data["shard_split"]) == {"train", "tuning", "held_out"}
    ev = events_from_meds(data)
    assert set(ev["availability_basis"]) == {"record_start", "assumed"}
    labels = read_meds_labels(meds_root / "labels")
    table, prov = meds_task_table(data, labels, read_meds_splits(meds_root), window_hours=24)
    assert {"instance_id", "index_time", "label", "split"} <= set(table.columns)
    feats = [c for c in table.columns if "__" in c]
    r = audit(table, "label", "split", dataset="meds", patient_id="subject_id", stay_id="instance_id",
              index_time="index_time", feature_columns=feats, events=prov, checks=["entity_overlap", "event_timing"])
    timing = {f.leakage_type: f for f in r.by_check("event_timing")}
    assert timing["FUTURE_EVENT"].status == Status.PASS and timing["UNDATED_SOURCE"].status == Status.PASS
    assert r.by_check("entity_overlap")[0].status == Status.PASS
    rc = main(["meds", "--root", str(meds_root), "--labels", str(meds_root / "labels"), "--window-hours", "24",
               "--fail-on", "never"])
    assert rc == 0


def test_fhir_two_clocks_and_billing():
    bundle = {"resourceType": "Bundle", "entry": [
        {"resource": {"resourceType": "Patient", "id": "p1", "deceasedDateTime": "2024-03-05T10:00:00Z"}},
        {"resource": {"resourceType": "Encounter", "id": "e1", "subject": {"reference": "Patient/p1"},
                      "period": {"start": "2024-03-01T08:00:00Z", "end": "2024-03-05T10:00:00Z"},
                      "hospitalization": {"dischargeDisposition": {"coding": [{"code": "exp"}]}}}},
        {"resource": {"resourceType": "Observation", "id": "o1", "subject": {"reference": "Patient/p1"},
                      "encounter": {"reference": "Encounter/e1"},
                      "code": {"coding": [{"system": "http://loinc.org", "code": "2524-7"}]},
                      "effectiveDateTime": "2024-03-01T09:00:00Z", "issued": "2024-03-01T13:00:00Z",
                      "valueQuantity": {"value": 3.1, "unit": "mmol/L"}}},
        {"resource": {"resourceType": "Observation", "id": "o2", "subject": {"reference": "Patient/p1"},
                      "encounter": {"reference": "Encounter/e1"}, "code": {"coding": [{"code": "85354-9"}]},
                      "effectiveDateTime": "2024-03-01T09:00:00Z",
                      "component": [{"code": {"coding": [{"code": "8480-6"}]}, "valueQuantity": {"value": 120}},
                                    {"code": {"coding": [{"code": "8462-4"}]}, "valueQuantity": {"value": 70}}]}},
        {"resource": {"resourceType": "Condition", "id": "c1", "subject": {"reference": "Patient/p1"},
                      "encounter": {"reference": "Encounter/e1"},
                      "category": [{"coding": [{"code": "encounter-diagnosis"}]}],
                      "code": {"coding": [{"code": "N17.9"}]}, "onsetDateTime": "2024-03-01T08:00:00Z"}},
        {"resource": {"resourceType": "Claim", "id": "cl1", "patient": {"reference": "Patient/p1"},
                      "created": "2024-03-10T00:00:00Z", "billablePeriod": {"start": "2024-03-01", "end": "2024-03-05"},
                      "item": [{"encounter": [{"reference": "Encounter/e1"}]}],
                      "diagnosis": [{"diagnosisCodeableConcept": {"coding": [{"code": "Z51.5"}]}}]}},
    ]}
    tables = flatten_fhir(bundle)
    assert tables["patient"].loc[0, "deceased"] == 1.0
    assert len(tables["observation"]) == 3
    ev = events_from_fhir(bundle).set_index("variable")
    assert ev.loc["2524-7", "availability_basis"] == "recorded"
    assert ev.loc["2524-7", "available_time"] - ev.loc["2524-7", "event_time"] == pd.Timedelta(hours=4)
    assert ev.loc["8480-6", "availability_basis"] == "assumed"
    dx = ev[ev["source"].str.startswith("condition")]
    assert dx["availability_basis"].iloc[0] == "encounter_end" and dx["available_time"].iloc[0] == pd.Timestamp("2024-03-05 10:00")
    cl = ev[ev["source"].str.startswith("claim")].iloc[0]
    assert cl["available_time"] == pd.Timestamp("2024-03-10")


def test_mechanism_catalogue_and_detection(cohort):
    tab = mechanism_table()
    assert {f"E{i:02d}" for i in range(1, 18)} <= set(tab["id"]) and {"S01", "S02"} <= set(tab["id"])
    assert all(m.clean_order and m.leaky_order for m in MECHANISMS.values())
    cohort["split"] = np.where(np.arange(len(cohort)) % 4 == 0, "test", "train")
    r = audit(cohort, "died", "split", patient_id="uniquepid", declarations={"hyperparameters_tuned_without_test": False})
    d = detection(r, "E01b")
    assert d["detected"] and d["least_basis"] == "data" and "entity_overlap" in d["checks"]
    d15 = detection(r, "E15")
    assert d15["detected"] and not d15["detected_verified"] and d15["least_basis"] == "declaration"
    assert "ENTITY_OVERLAP" in false_alarms(r)
    with pytest.raises(KeyError):
        detection(r, "E99")


def test_checklist_prefilled_from_audit(cohort):
    cohort["split"] = np.where(cohort["uniquepid"].str[-1].isin(list("01")), "test", "train")
    r = audit(cohort, "died", "split", patient_id="uniquepid", declarations={"test_set_used_once": True})
    cl = checklist(r).set_index("item")
    assert cl.loc["E01", "audit"] == "verified pass"
    assert cl.loc["E02", "audit"] == "not verified"
    assert cl.loc["E15", "audit"].startswith("declared")
    assert "ranking" not in " ".join(cl.columns)
    assert checklist_markdown().startswith("| Item | Question")


def test_injection_suite_small():
    from icu_leakage_check.benchmark import run_suite, summarise_suite

    res = run_suite(seeds=[5], n_patients=500, modes=("full",))
    assert res["clean"]["verified_false_alarms"].eq("").all()
    assert res["clean"]["checks_run"].iloc[0] == res["clean"]["checks_total"].iloc[0]
    det = res["detection"]
    assert det["detected_verified"].all(), det.loc[~det["detected_verified"], "mechanism"].tolist()
    s = summarise_suite(res)
    assert set(s.columns) >= {"mechanism", "mode", "cases", "detected"}


def test_cli_new_commands(tmp_path, cohort, capsys):
    for cmd in (["datasets"], ["rules"], ["checks"], ["mechanisms"], ["taxonomy"], ["schema", "--dataset", "sicdb"]):
        assert main(cmd) == 0
    assert main(["schema", "--atlas", "--out", str(tmp_path / "atlas.csv")]) == 0
    assert len(pd.read_csv(tmp_path / "atlas.csv")) > 100
    assert main(["schema", "--dataset", "hirid", "--out", str(tmp_path / "hirid.json")]) == 0
    assert json.loads((tmp_path / "hirid.json").read_text())["name"] == "hirid"
    assert main(["checklist", "--out", str(tmp_path / "cl.md")]) == 0
    cohort["split"] = np.where(cohort["uniquepid"].str[-1].isin(list("01")), "test", "train")
    p = tmp_path / "d.csv"
    cohort.to_csv(p, index=False)
    card = tmp_path / "card.md"
    rc = main(["audit", "--data", str(p), "--label", "died", "--split", "split", "--dataset", "eicu",
               "--index-time", "index_offset", "--outcome-time", "death_offset", "--mode", "table",
               "--card", str(card), "--fail-on", "high"])
    out = capsys.readouterr().out
    assert rc == 0 and card.exists() and "evidence: table" in out
    zig = tmp_path / "zig"
    zig.mkdir()
    pd.DataFrame({"INP_NO": ["A"], "ChartTime": [1.0], "heart_rate": [80]}).to_csv(zig / "dtNursingChart.csv", index=False)
    assert main(["schema-check", "--dataset", "zigong", "--root", str(zig)]) == 0
