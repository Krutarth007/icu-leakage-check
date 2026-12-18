"""Timing specification for MIMIC-IV-ED (emergency department module, version 2.x).

``stay_id`` here identifies an emergency department stay and is unrelated to
the ICU ``stay_id`` of MIMIC-IV; ``hadm_id`` links an ED stay that led to
admission to MIMIC-IV hospital data.
"""

from __future__ import annotations

from .base import DOCUMENTED, STATIC, TIMED, UNTIMED, DatasetSchema, spec

MIMIC_IV_ED = DatasetSchema(
    name="mimic-iv-ed",
    title="MIMIC-IV Emergency Department module",
    version="2.2",
    verification=DOCUMENTED,
    time_kind="datetime",
    date_shift="per_patient",
    time_origin="calendar datetimes shifted per patient (same shift as MIMIC-IV)",
    patient_id="subject_id",
    encounter_id="hadm_id",
    stay_id="stay_id",
    site_id=None,
    modules=("ed",),
    aliases=("mimic-iv-ed", "mimic_iv_ed", "mimiciv_ed", "mimic-ed"),
    references=("https://physionet.org/content/mimic-iv-ed/",),
    notes=(
        "Triage values are recorded at arrival and carry no time of their own. ED diagnoses are assigned "
        "at ED discharge, and the disposition encodes admission or death, so both are hindsight for models "
        "scored at triage."
    ),
)

MIMIC_IV_ED.add(spec(
    "edstays", STATIC, "One row per emergency department stay.", module="ed",
    id_columns=("subject_id", "hadm_id", "stay_id"), entity_column="stay_id",
    event_time="intime",
    datetime_columns=("intime", "outtime"),
    hindsight_columns=("outtime", "disposition", "hadm_id"),
    notes="disposition (for example ADMITTED, HOME or EXPIRED) and the presence of hadm_id are known at ED discharge.",
))
MIMIC_IV_ED.add(spec(
    "triage", STATIC, "Triage vital signs, acuity and chief complaint, recorded at arrival.", module="ed",
    id_columns=("subject_id", "stay_id"), entity_column="stay_id",
))
MIMIC_IV_ED.add(spec(
    "vitalsign", TIMED, "Vital signs during the ED stay.", module="ed",
    id_columns=("subject_id", "stay_id"), entity_column="stay_id",
    event_time="charttime",
    wide_value_columns=("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"),
    datetime_columns=("charttime",),
))
MIMIC_IV_ED.add(spec(
    "medrecon", TIMED, "Medication reconciliation.", module="ed",
    id_columns=("subject_id", "stay_id"), entity_column="stay_id",
    event_time="charttime", variable_column="name",
    datetime_columns=("charttime",),
))
MIMIC_IV_ED.add(spec(
    "pyxis", TIMED, "Medications dispensed from the automated cabinet.", module="ed",
    id_columns=("subject_id", "stay_id"), entity_column="stay_id",
    event_time="charttime", variable_column="name",
    datetime_columns=("charttime",),
))
MIMIC_IV_ED.add(spec(
    "diagnosis", UNTIMED, "ED discharge diagnoses.", module="ed",
    id_columns=("subject_id", "stay_id"), entity_column="stay_id",
    variable_column="icd_code", code_columns=("icd_code",),
    hindsight_columns=("seq_num", "icd_title"),
    availability_note="Assigned at ED discharge.",
))
