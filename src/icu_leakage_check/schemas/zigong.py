"""Timing specification for the Zigong Fourth People's Hospital critical care database (version 1.1).

Event times are offsets in hours from hospital admission (admission is zero);
canonical events convert them to minutes. Many patients were admitted to a
ward before moving to an ICU, so an ICU-anchored prediction time must add the
time of ICU entry. Post-discharge death and follow-up dates are calendar
dates rather than offsets.

Some time and value column names could not be confirmed from public
documentation; this registry lists candidate names, and
``icu-leakage-check schema-check --dataset zigong --root <folder>`` reports
which ones a local copy actually has.
"""

from __future__ import annotations

from .base import HOURS, PARTIAL, STATIC, TIMED, UNTIMED, DatasetSchema, spec

ZIGONG = DatasetSchema(
    name="zigong",
    title="Critical care database comprising patients with infection at Zigong Fourth People's Hospital",
    version="1.1",
    verification=PARTIAL,
    time_kind=HOURS,
    date_shift="relative",
    time_origin="hospital admission (hours; converted to minutes)",
    patient_id="patient_id",
    encounter_id="inp_no",
    stay_id="inp_no",
    site_id=None,
    aliases=("zigong", "zigong-icu", "icu-infection-zigong"),
    references=(
        "https://physionet.org/content/icu-infection-zigong-fourth/",
        "https://doi.org/10.3389/fpubh.2022.852410",
    ),
    notes=(
        "PATIENT_ID identifies the patient and INP_NO the hospital admission. dtICD.Status_Discharge is coded "
        "'dead' for every diagnosis of a patient who died in hospital, so it encodes the outcome. Drug times "
        "are prescription times, not administration times."
    ),
)

ZIGONG.add(spec(
    "dtBaseline", STATIC, "One row per admission: demographics, admitting department, discharge times.",
    id_columns=("patient_id", "inp_no"), entity_column="inp_no",
    hindsight_columns=("icu_discharge_time", "discharge_date_time"),
    notes="ICU and hospital discharge times are offsets known only at discharge.",
))
ZIGONG.add(spec(
    "dtNursingChart", TIMED, "Nurse-charted vital signs, scores, lines and notes (wide format).",
    id_columns=("inp_no",), entity_column="inp_no",
    event_time="charttime",
    wide_value_columns=("*",),
    proxy_text_columns=("nursing_desc",),
    availability_note="One time per row; entry time is not recorded, so availability is assumed.",
))
ZIGONG.add(spec(
    "dtLab", TIMED, "Laboratory results, including tests before admission.",
    id_columns=("inp_no",), entity_column="inp_no",
    event_time="report_time",
    variable_column="item", value_column="result",
    aliases={
        "report_time": ("reporttime", "labtime", "lab_time", "test_time", "sampling_time", "collect_time", "time"),
        "result": ("labvalue", "value", "test_result", "result_value"),
        "item": ("item_name", "itemname", "test_item"),
    },
    availability_note="Confirm with schema-check whether the time column is the report or the sampling time.",
))
ZIGONG.add(spec(
    "dtDrugs", TIMED, "Medication orders from the hospital information system.",
    id_columns=("patient_id", "inp_no"), entity_column="inp_no",
    event_time="drug_time",
    variable_column="drug_name", value_column="dosage",
    aliases={
        "drug_time": ("datatime", "datetime", "time", "order_time", "prescription_time"),
        "drug_name": ("drugname", "drug"),
        "dosage": ("dose", "formula"),
    },
    availability_note=("The time is the prescription time, not the administration time. If the local copy has "
                       "no INP_NO, pass entity_column='patient_id' and map events to admissions by time."),
))
ZIGONG.add(spec(
    "dtICD", UNTIMED, "ICD-10 diagnoses with descriptions.",
    id_columns=("patient_id", "inp_no"), entity_column="inp_no",
    variable_column="icd_code", code_columns=("icd_code",),
    outcome_columns=("status_discharge",),
    aliases={"icd_code": ("icd10", "icd", "icd_10")},
    availability_note="Diagnoses are discharge diagnoses; Status_Discharge records death.",
))
ZIGONG.add(spec(
    "dtTransfer", TIMED, "Department-to-department transfers.",
    id_columns=("patient_id", "inp_no"), entity_column="inp_no",
    event_time="starttime", end_time="stoptime",
    variable_column="department",
    aliases={
        "starttime": ("start_time", "transfer_time", "time", "in_time"),
        "stoptime": ("stop_time", "end_time", "out_time"),
        "department": ("dept", "transfer_department", "to_department"),
    },
    file_aliases=("dtTansfer",),
))
ZIGONG.add(spec(
    "dtOutCome", STATIC, "Follow-up outcomes including death and SF-36 scores.",
    id_columns=("patient_id",), entity_column="patient_id",
    outcome_columns=("death_date",),
    hindsight_columns=("follow_date",),
    notes="Death_Date is hours from admission for in-hospital deaths and a date for later deaths.",
))
