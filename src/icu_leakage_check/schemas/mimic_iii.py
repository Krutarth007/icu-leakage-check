"""Timing specification for MIMIC-III (version 1.4).

MIMIC-III combines two ICU information systems: CareVue (2001 to 2008) and
MetaVision (2008 to 2012), recorded in ``icustays.dbsource``. Input and
procedure events are split by system. Laboratory results carry no result
time, so their availability cannot be verified from the database.
"""

from __future__ import annotations

from .base import DATE_ONLY, DICTIONARY, DOCUMENTED, STATIC, TIMED, UNTIMED, DatasetSchema, spec

MIMIC_III = DatasetSchema(
    name="mimic-iii",
    title="Medical Information Mart for Intensive Care III",
    version="1.4",
    verification=DOCUMENTED,
    time_kind="datetime",
    date_shift="per_patient",
    time_origin="calendar datetimes shifted per patient",
    patient_id="subject_id",
    encounter_id="hadm_id",
    stay_id="icustay_id",
    site_id=None,
    aliases=("mimic-iii", "mimic_iii", "mimiciii", "mimic3", "mimic-3"),
    references=(
        "https://mimic.mit.edu/docs/iii/",
        "https://doi.org/10.1038/sdata.2016.35",
    ),
    notes=(
        "Dates are shifted per patient and no calendar period is released, so temporal validation across "
        "patients is not possible; icustays.dbsource only separates the CareVue (2001 to 2008) and MetaVision "
        "(2008 to 2012) eras. MIMIC-III and MIMIC-IV overlap for 2008 to 2012 admissions. labevents has no "
        "result time, so laboratory availability cannot be verified."
    ),
)

_ID3 = ("subject_id", "hadm_id", "icustay_id")

MIMIC_III.add(spec(
    "patients", STATIC, "One row per patient.",
    id_columns=("subject_id",), entity_column="subject_id",
    datetime_columns=("dob", "dod", "dod_hosp", "dod_ssn"),
    outcome_columns=("dod", "dod_hosp", "dod_ssn", "expire_flag"),
    notes="dod_ssn includes deaths recorded in the social security death index after discharge.",
))
MIMIC_III.add(spec(
    "admissions", STATIC, "One row per hospital admission.",
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="admittime",
    datetime_columns=("admittime", "dischtime", "deathtime", "edregtime", "edouttime"),
    hindsight_columns=("dischtime", "discharge_location", "edouttime"),
    outcome_columns=("deathtime", "hospital_expire_flag"),
    notes="discharge_location includes DEAD/EXPIRED and hospice, so it encodes the outcome.",
))
MIMIC_III.add(spec(
    "icustays", STATIC, "One row per ICU stay.",
    id_columns=_ID3, entity_column="icustay_id",
    event_time="intime",
    datetime_columns=("intime", "outtime"),
    hindsight_columns=("outtime", "los", "last_careunit", "last_wardid"),
))
MIMIC_III.add(spec(
    "callout", TIMED, "ICU discharge planning requests.",
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="createtime", available_time="createtime",
    variable_column="callout_service", value_column="callout_status",
    datetime_columns=("createtime", "updatetime", "acknowledgetime", "outcometime",
                      "firstreservationtime", "currentreservationtime"),
    hindsight_columns=("callout_outcome", "outcometime", "discharge_wardid"),
    notes="A call-out signals planned ICU discharge; its outcome fields are known later.",
))
MIMIC_III.add(spec(
    "chartevents", TIMED, "Charted observations in the ICU.",
    id_columns=_ID3, entity_column="icustay_id",
    event_time="charttime", available_time="storetime",
    variable_column="itemid", value_column="valuenum",
    datetime_columns=("charttime", "storetime"),
    proxy_text_columns=("value",),
    availability_note="storetime is when staff entered or validated the value.",
))
MIMIC_III.add(spec(
    "datetimeevents", TIMED, "Charted date-valued observations.",
    id_columns=_ID3, entity_column="icustay_id",
    event_time="charttime", available_time="storetime",
    variable_column="itemid", value_column="value",
    datetime_columns=("charttime", "storetime", "value"),
))
MIMIC_III.add(spec(
    "inputevents_cv", TIMED, "Inputs charted in CareVue (2001 to 2008).",
    id_columns=_ID3 + ("orderid", "linkorderid"), entity_column="icustay_id",
    event_time="charttime", available_time="storetime",
    variable_column="itemid", value_column="amount",
    datetime_columns=("charttime", "storetime"),
    availability_note="CareVue amounts are charted at the end of the period they cover.",
))
MIMIC_III.add(spec(
    "inputevents_mv", TIMED, "Inputs recorded in MetaVision (2008 to 2012).",
    id_columns=_ID3 + ("orderid", "linkorderid"), entity_column="icustay_id",
    event_time="starttime", available_time="storetime", end_time="endtime",
    variable_column="itemid", value_column="amount",
    datetime_columns=("starttime", "endtime", "storetime"),
    hindsight_columns=("statusdescription",),
    available_time_alternatives={"starttime": "rate known when the infusion starts"},
    availability_note="amount covers the interval to endtime; storetime may be written when the record is completed.",
))
MIMIC_III.add(spec(
    "outputevents", TIMED, "Patient outputs such as urine.",
    id_columns=_ID3, entity_column="icustay_id",
    event_time="charttime", available_time="storetime",
    variable_column="itemid", value_column="value",
    datetime_columns=("charttime", "storetime"),
))
MIMIC_III.add(spec(
    "procedureevents_mv", TIMED, "Procedures recorded in MetaVision.",
    id_columns=_ID3 + ("orderid", "linkorderid"), entity_column="icustay_id",
    event_time="starttime", available_time="storetime", end_time="endtime",
    variable_column="itemid", value_column="value",
    datetime_columns=("starttime", "endtime", "storetime"),
    hindsight_columns=("statusdescription",),
    available_time_alternatives={"starttime": "state known when the procedure starts"},
))
MIMIC_III.add(spec(
    "labevents", TIMED, "Laboratory measurements, including outpatient tests.",
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="charttime",
    variable_column="itemid", value_column="valuenum",
    datetime_columns=("charttime",),
    availability_note="charttime is the specimen time; no result time is recorded, so availability is "
                      "assumed equal to charttime and cannot be verified.",
))
MIMIC_III.add(spec(
    "microbiologyevents", TIMED, "Cultures, organisms and susceptibilities.",
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="charttime", event_time_fallback="chartdate",
    variable_column="spec_type_desc", value_column="org_name",
    datetime_columns=("chartdate", "charttime"),
    hindsight_columns=("org_name", "ab_name", "interpretation"),
    availability_note="Only the specimen time is recorded; organisms and susceptibilities are reported days later.",
))
MIMIC_III.add(spec(
    "noteevents", TIMED, "Clinical notes.",
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="charttime", event_time_fallback="chartdate", available_time="storetime",
    variable_column="category", value_column="text",
    datetime_columns=("chartdate", "charttime", "storetime"),
    proxy_text_columns=("text",),
    availability_note="Discharge summaries have only chartdate and summarise the whole admission.",
))
MIMIC_III.add(spec(
    "diagnoses_icd", UNTIMED, "Billing diagnoses for the admission (ICD-9).",
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    variable_column="icd9_code", code_columns=("icd9_code",),
    hindsight_columns=("seq_num",),
    availability_note="Assigned after discharge; codes of earlier admissions are legitimate predictors.",
))
MIMIC_III.add(spec(
    "procedures_icd", UNTIMED, "Billed procedures (ICD-9), without dates.",
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    variable_column="icd9_code", code_columns=("icd9_code",),
    hindsight_columns=("seq_num",),
))
MIMIC_III.add(spec(
    "drgcodes", UNTIMED, "Diagnosis-related groups.",
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    variable_column="drg_code",
    hindsight_columns=("drg_type", "drg_code", "description", "drg_severity", "drg_mortality"),
))
MIMIC_III.add(spec(
    "cptevents", DATE_ONLY, "Current Procedural Terminology billing events.",
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="chartdate", variable_column="cpt_cd", code_columns=("cpt_cd",),
    datetime_columns=("chartdate",),
    notes="chartdate is often missing; billing events are coded after the service.",
))
MIMIC_III.add(spec(
    "prescriptions", DATE_ONLY, "Medication prescriptions with day-resolution dates.",
    id_columns=_ID3, entity_column="hadm_id",
    event_time="startdate", end_time="enddate",
    variable_column="drug", value_column="dose_val_rx",
    datetime_columns=("startdate", "enddate"),
))
MIMIC_III.add(spec(
    "services", TIMED, "Clinical service changes.",
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="transfertime", variable_column="curr_service",
    datetime_columns=("transfertime",),
))
MIMIC_III.add(spec(
    "transfers", TIMED, "Ward and unit movements.",
    id_columns=_ID3, entity_column="hadm_id",
    event_time="intime", end_time="outtime",
    variable_column="curr_careunit", value_column="eventtype",
    datetime_columns=("intime", "outtime"),
    hindsight_columns=("los",),
))
for _name, _desc in (
    ("d_items", "ICU item dictionary."),
    ("d_labitems", "Laboratory item dictionary."),
    ("d_icd_diagnoses", "ICD-9 diagnosis dictionary."),
    ("d_icd_procedures", "ICD-9 procedure dictionary."),
    ("d_cpt", "CPT dictionary."),
    ("caregivers", "Caregiver identifiers."),
):
    MIMIC_III.add(spec(_name, DICTIONARY, _desc))
