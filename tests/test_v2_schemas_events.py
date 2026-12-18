"""Registries, conformance checks, unit conversion and availability bases."""

import json

import numpy as np
import pandas as pd
import pytest

from icu_leakage_check import (
    assign_availability,
    build_window_features,
    check_schema,
    clock_manifest,
    events_from_table,
    find_table,
    index_times_from_start,
    read_table,
)
from icu_leakage_check.schemas import (
    BUILTIN_SCHEMAS,
    DatasetSchema,
    clock_atlas,
    get_schema,
    list_datasets,
    load_schema,
    register_schema,
)


def test_every_builtin_registry_round_trips_through_dict():
    for s in BUILTIN_SCHEMAS:
        again = DatasetSchema.from_dict(s.to_dict())
        assert again.digest() == s.digest(), s.name
        assert get_schema(s.name) is s
        for a in s.aliases:
            assert get_schema(a) is s


def test_list_and_atlas_cover_all_registries():
    ds = list_datasets()
    assert {"mimic-iv", "eicu", "mimic-iii", "mimic-iv-ed", "amsterdamumcdb", "hirid", "sicdb", "zigong", "omop", "meds",
            "fhir"} <= set(ds["dataset"])
    assert set(ds.loc[ds["dataset"].isin(["mimic-iv", "eicu"]), "verification"]) == {"validated"}
    assert ds.set_index("dataset").loc["zigong", "verification"] == "partial"
    atlas = clock_atlas()
    assert {"clinical_time", "availability_time"} <= set(atlas.columns)
    am = atlas[(atlas["dataset"] == "amsterdamumcdb") & (atlas["table"] == "numericitems")].iloc[0]
    assert am["clinical_time"] == "measuredat" and am["availability_time"] == "registeredat"
    sic = atlas[(atlas["dataset"] == "sicdb") & (atlas["table"] == "data_float_h")].iloc[0]
    assert "fixed delay" in sic["availability_time"]


def test_custom_schema_from_json(tmp_path):
    spec = {
        "name": "my-ehr", "time_kind": "datetime", "patient_id": "person_id", "encounter_id": "visit_id",
        "tables": [
            {"name": "labs", "timing": "timed", "entity_column": "visit_id", "event_time": "collected_at",
             "available_time": "resulted_at", "variable_column": "test", "value_column": "value"},
            {"name": "billing_dx", "timing": "untimed", "entity_column": "visit_id", "variable_column": "icd10"},
        ],
    }
    p = tmp_path / "my_ehr.json"
    p.write_text(json.dumps(spec))
    s = load_schema(str(p))
    assert get_schema("my-ehr") is s and get_schema(str(p)).name == "my-ehr"
    t0 = pd.Timestamp("2024-01-01 08:00")
    labs = pd.DataFrame({"visit_id": [1, 1], "test": ["k", "k"], "value": [4.0, 5.0],
                         "collected_at": [t0, t0 + pd.Timedelta(hours=2)],
                         "resulted_at": [t0 + pd.Timedelta(hours=1), t0 + pd.Timedelta(hours=5)]})
    ev = events_from_table(labs, "labs", "my-ehr")
    assert list(ev["availability_basis"]) == ["recorded", "recorded"]
    f = build_window_features(ev, pd.DataFrame({"entity_id": [1], "index_time": [t0 + pd.Timedelta(hours=3)]}),
                              aggregations=("last",))
    assert f.loc[1, "k__last"] == 4.0
    with pytest.raises(ValueError):
        register_schema(DatasetSchema.from_dict(dict(spec, tables=[])))


def test_offsets_are_converted_to_minutes():
    # AmsterdamUMCdb: milliseconds since first admission, two clocks
    num = pd.DataFrame({"admissionid": [7, 7], "item": ["Hb", "Hb"], "value": [7.1, 6.5],
                        "measuredat": [3_600_000, 7_200_000], "registeredat": [3_900_000, 9_000_000]})
    ev = events_from_table(num, "numericitems", "amsterdamumcdb")
    assert list(ev["event_time"]) == [60.0, 120.0] and list(ev["available_time"]) == [65.0, 150.0]
    # SICdb: seconds, hourly aggregates available an hour later
    fh = pd.DataFrame({"caseid": [1], "dataid": [701], "offset": [7200], "val": [80.0]})
    ev = events_from_table(fh, "data_float_h", "sicdb")
    assert ev.loc[0, "event_time"] == 120.0 and ev.loc[0, "available_time"] == 180.0
    assert ev.loc[0, "availability_basis"] == "fixed_delay"
    # Zigong: hours from admission, single clock
    nc = pd.DataFrame({"INP_NO": ["A1"], "ChartTime": [1.5], "heart_rate": [88], "temperature": [37.2]})
    ev = events_from_table(nc, "dtNursingChart", "zigong")
    assert set(ev["variable"]) == {"heart_rate", "temperature"} and set(ev["event_time"]) == {90.0}
    assert set(ev["availability_basis"]) == {"assumed"}
    idx = index_times_from_start(pd.DataFrame({"admissionid": [7], "admittedat": [86_400_000]}), "admissionid",
                                 "admittedat", hours=24, dataset="amsterdamumcdb")
    assert idx.loc[0, "index_time"] == 2880.0


def test_column_aliases_resolve():
    lab = pd.DataFrame({"inp_no": ["A"], "labtime": [2.0], "item": ["CRP"], "labvalue": [12.0]})
    ev = events_from_table(lab, "dtLab", "zigong")
    assert ev.loc[0, "event_time"] == 120.0 and ev.loc[0, "value"] == 12.0 and ev.loc[0, "variable"] == "CRP"


def test_availability_override_and_bases():
    t0 = pd.Timestamp("2150-01-01")
    inp = pd.DataFrame({"stay_id": [1], "itemid": [221906], "amount": [10.0], "starttime": [t0],
                        "endtime": [t0 + pd.Timedelta(hours=4)], "storetime": [t0 + pd.Timedelta(hours=4)]})
    rec = events_from_table(inp, "inputevents", "mimic-iv")
    ovr = events_from_table(inp, "inputevents", "mimic-iv", available_time="starttime")
    assert rec.loc[0, "availability_basis"] == "recorded" and rec.loc[0, "available_time"] == t0 + pd.Timedelta(hours=4)
    assert ovr.loc[0, "availability_basis"] == "override" and ovr.loc[0, "available_time"] == t0
    with pytest.raises(KeyError):
        events_from_table(inp, "inputevents", "mimic-iv", available_time="nope")
    omr = pd.DataFrame({"subject_id": [1], "chartdate": [pd.Timestamp("2150-01-02")], "result_name": ["Weight"], "result_value": [70]})
    ev = events_from_table(omr, "omr", "mimic-iv")
    assert ev.loc[0, "availability_basis"] == "date_resolution" and ev.loc[0, "available_time"] == pd.Timestamp("2150-01-03")
    meas = pd.DataFrame({"visit_occurrence_id": [1, 1], "measurement_concept_id": [1, 1], "value_as_number": [1.0, 2.0],
                         "measurement_datetime": [pd.NaT, t0 + pd.Timedelta(hours=3)],
                         "measurement_date": [pd.Timestamp("2150-01-01"), pd.Timestamp("2150-01-01")]})
    ev = events_from_table(meas, "measurement", "omop")
    assert list(ev["availability_basis"]) == ["date_resolution", "assumed"]
    assert ev.loc[0, "available_time"] == pd.Timestamp("2150-01-02")
    man = clock_manifest(pd.concat([rec, ev]))
    assert {"source", "events", "share_unverified"} <= set(man.columns)
    moved = assign_availability(ev, ev["availability_basis"] == "assumed", {1: t0 + pd.Timedelta(days=5)}, basis="encounter_end")
    assert moved.loc[1, "available_time"] == t0 + pd.Timedelta(days=5) and moved.loc[1, "availability_basis"] == "encounter_end"


def test_static_hindsight_columns_need_encounter_end():
    adm = pd.DataFrame({"hadm_id": [1], "admittime": [pd.Timestamp("2150-01-01")],
                        "dischtime": [pd.Timestamp("2150-01-05")], "admission_type": ["URGENT"]})
    ev = events_from_table(adm, "admissions", "mimic-iv", value_columns=["dischtime", "admission_type"])
    b = dict(zip(ev["variable"], ev["availability_basis"]))
    assert b["admission_type"] == "record_start" and b["dischtime"] == "missing"


def test_find_table_file_aliases_and_part_folders(tmp_path):
    pytest.importorskip("pyarrow")
    zig = tmp_path / "zigong"
    zig.mkdir()
    pd.DataFrame({"INP_NO": ["A"], "start_time": [1.0], "dept": ["ICU"]}).to_csv(zig / "dtTansfer.csv", index=False)
    assert find_table(zig, "dtTransfer", "zigong").name == "dtTansfer.csv"
    obs = tmp_path / "hirid" / "observation_tables" / "parquet"
    obs.mkdir(parents=True)
    t0 = pd.Timestamp("2150-01-01")
    for i in range(2):
        pd.DataFrame({"patientid": [i], "datetime": [t0], "entertime": [t0 + pd.Timedelta(minutes=5)],
                      "variableid": [200], "value": [80.0 + i]}).to_parquet(obs / f"part-{i}.parquet")
    df = read_table(tmp_path / "hirid", "observation_tables", "hirid")
    assert len(df) == 2 and pd.api.types.is_datetime64_any_dtype(df["datetime"])
    ev = events_from_table(df, "observation_tables", "hirid")
    assert (ev["available_time"] - ev["event_time"]).eq(pd.Timedelta(minutes=5)).all()
    rep = check_schema(tmp_path / "zigong", "zigong", tables=["dtTransfer"])
    row = rep[(rep["role"] == "event_time")].iloc[0]
    assert row["present"] and row["resolved_as"] == "start_time"


def test_truncation_and_prorating_with_compact_float32_events():
    """Regression: running intervals stored as float32 are prorated without dtype errors (pandas 3)."""
    from icu_leakage_check import audit, build_window_features

    ev = pd.DataFrame({
        "entity_id": [1, 1, 2, 2], "variable": ["drug_amount", "lab", "drug_amount", "lab"],
        "value": np.array([7.3, 2.0, 5.1, 3.0], dtype="float32"),
        "event_time": np.array([1000.0, 100.0, 1200.0, 200.0], dtype="float32"),
        "available_time": np.array([1000.0, 150.0, 1200.0, 260.0], dtype="float32"),
        "end_time": np.array([1913.0, np.nan, 1777.0, np.nan], dtype="float32"),
        "source": "inputevents", "availability_basis": "recorded",
    })
    idx = pd.DataFrame({"entity_id": [1, 2], "index_time": [1440.0, 1440.0]})
    f = build_window_features(ev, idx, window=1440, aggregations=("sum",))
    assert np.isclose(f.loc[1, "drug_amount__sum"], 7.3 * 440 / 913, rtol=1e-5)

    def builder(raw, index):
        return build_window_features(raw, index, window=1440, aggregations=("sum",))

    data = pd.DataFrame({"stay_id": [1, 2] * 20, "y": [0, 1] * 20, "split": ["train"] * 30 + ["test"] * 10,
                         "index_time": 1440.0, "x": np.arange(40.0)})
    data["stay_id"] = np.arange(40) % 2 + 1
    r = audit(data, "y", "split", stay_id="stay_id", index_time="index_time", feature_columns=["x"],
              raw_events=ev, feature_builder=builder, checks=["truncation_invariance"])
    rec = [c for c in r.checks if c.check_id == "truncation_invariance"][0]
    assert rec.executed and str(rec.status) == "pass"
