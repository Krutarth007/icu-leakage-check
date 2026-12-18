"""Timing specification for MIMIC-IV (hosp, icu and note modules, versions 2.x and 3.x).

The MIMIC-IV-ED module is described separately in :mod:`.mimic_iv_ed`, because
its ``stay_id`` identifies an emergency department stay, not an ICU stay.
"""

from __future__ import annotations

from .base import DATE_ONLY, DICTIONARY, LINKED, STATIC, TIMED, UNTIMED, VALIDATED, DatasetSchema, spec

MIMIC_IV = DatasetSchema(
    name="mimic-iv",
    title="Medical Information Mart for Intensive Care IV (hosp, icu and note modules)",
    version="2.2 and 3.x",
    verification=VALIDATED,
    time_kind="datetime",
    date_shift="per_patient",
    time_origin="calendar datetimes shifted per patient",
    patient_id="subject_id",
    encounter_id="hadm_id",
    stay_id="stay_id",
    site_id=None,
    calendar_columns=("anchor_year_group",),
    modules=("hosp", "icu", "note"),
    aliases=("mimic-iv", "mimic_iv", "mimiciv", "mimic4", "mimic-4", "mimic"),
    references=(
        "https://mimic.mit.edu/docs/iv/",
        "https://doi.org/10.1038/s41597-022-01899-x",
    ),
    notes=(
        "Dates are shifted per patient into the future, so absolute dates cannot be compared across "
        "patients. anchor_year_group in the patients table gives the true three-year period and is the "
        "only valid basis for temporal ordering across patients. MIMIC-IV and MIMIC-III both contain 2008 "
        "to 2012 admissions, so one cannot externally validate the other without removing that period."
    ),
)

_H, _I, _N = "hosp", "icu", "note"
_INTERVAL_NOTE = (
    "storetime is written when the record is saved, which for running infusions and procedures is often "
    "when they are completed; starttime is when the rate or state became known at the bedside. Pass "
    "available_time='starttime' to events_from_table to model a rate or state known at its start, and "
    "report that choice."
)
_INTERVAL_ALT = {"starttime": "rate or state known when the infusion or procedure starts"}

# ----------------------------------------------------------------------- hosp
MIMIC_IV.add(spec(
    "admissions", STATIC, "One row per hospital admission.", module=_H,
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="admittime",
    datetime_columns=("admittime", "dischtime", "deathtime", "edregtime", "edouttime"),
    hindsight_columns=("dischtime", "discharge_location", "edouttime"),
    outcome_columns=("deathtime", "hospital_expire_flag"),
    notes="discharge_location includes DIED and HOSPICE, so it encodes the outcome.",
))
MIMIC_IV.add(spec(
    "patients", STATIC, "One row per patient.", module=_H,
    id_columns=("subject_id",), entity_column="subject_id",
    outcome_columns=("dod",),
    calendar_columns=("anchor_year", "anchor_year_group"),
    notes="dod includes out-of-hospital deaths up to one year after the last discharge.",
))
MIMIC_IV.add(spec(
    "transfers", TIMED, "Ward and unit movements during the admission.", module=_H,
    id_columns=("subject_id", "hadm_id", "transfer_id"), entity_column="hadm_id",
    event_time="intime", end_time="outtime",
    variable_column="careunit", value_column="eventtype",
    datetime_columns=("intime", "outtime"),
    notes="Rows with eventtype 'discharge' are only known at discharge.",
))
MIMIC_IV.add(spec(
    "labevents", TIMED, "Laboratory measurements.", module=_H,
    id_columns=("labevent_id", "subject_id", "hadm_id", "specimen_id"), entity_column="hadm_id",
    event_time="charttime", available_time="storetime",
    variable_column="itemid", value_column="valuenum",
    datetime_columns=("charttime", "storetime"),
    availability_note="charttime is close to specimen collection; storetime is when the result was stored. "
                      "Preliminary and corrected results are not distinguished.",
))
MIMIC_IV.add(spec(
    "microbiologyevents", TIMED, "Cultures, organisms and susceptibilities.", module=_H,
    id_columns=("microevent_id", "subject_id", "hadm_id", "micro_specimen_id"), entity_column="hadm_id",
    event_time="charttime", event_time_fallback="chartdate",
    available_time="storetime", available_time_fallback="storedate",
    variable_column="test_name", value_column="org_name",
    datetime_columns=("chartdate", "charttime", "storedate", "storetime"),
    availability_note="Organism and susceptibility results are stored hours to days after the specimen time.",
))
MIMIC_IV.add(spec(
    "diagnoses_icd", UNTIMED, "Billing diagnoses for the admission.", module=_H,
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    variable_column="icd_code", code_columns=("icd_code",),
    hindsight_columns=("seq_num",),
    availability_note="Assigned after discharge for billing; available for the same admission only after it ends. "
                      "Codes of earlier admissions are legitimate predictors.",
))
MIMIC_IV.add(spec(
    "procedures_icd", DATE_ONLY, "Billed procedures with the date performed.", module=_H,
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="chartdate", variable_column="icd_code", code_columns=("icd_code",),
    datetime_columns=("chartdate",),
    hindsight_columns=("seq_num",),
    availability_note="Coded after discharge; chartdate has day resolution only.",
))
MIMIC_IV.add(spec(
    "drgcodes", UNTIMED, "Diagnosis-related group codes used for billing.", module=_H,
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    variable_column="drg_code",
    hindsight_columns=("drg_type", "drg_code", "description", "drg_severity", "drg_mortality"),
    availability_note="Assigned after discharge; drg_mortality is a risk-of-mortality grade.",
))
MIMIC_IV.add(spec(
    "hcpcsevents", DATE_ONLY, "Billed HCPCS events.", module=_H,
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="chartdate", variable_column="hcpcs_cd", code_columns=("hcpcs_cd",),
    datetime_columns=("chartdate",),
    availability_note="Coded for billing; day resolution only.",
))
MIMIC_IV.add(spec(
    "prescriptions", TIMED, "Medication prescriptions.", module=_H,
    id_columns=("subject_id", "hadm_id", "pharmacy_id", "poe_id"), entity_column="hadm_id",
    event_time="starttime", end_time="stoptime",
    variable_column="drug", value_column="dose_val_rx",
    datetime_columns=("starttime", "stoptime"),
    availability_note="No separate entry time; the pharmacy table holds entertime for the same orders.",
))
MIMIC_IV.add(spec(
    "pharmacy", TIMED, "Pharmacy orders.", module=_H,
    id_columns=("subject_id", "hadm_id", "pharmacy_id", "poe_id"), entity_column="hadm_id",
    event_time="starttime", available_time="entertime", end_time="stoptime",
    variable_column="medication", value_column="status",
    datetime_columns=("starttime", "stoptime", "entertime", "verifiedtime", "expirationdate"),
    hindsight_columns=("status",),
    notes="status reflects the final state of the order.",
))
MIMIC_IV.add(spec(
    "emar", TIMED, "Electronic medication administration records.", module=_H,
    id_columns=("subject_id", "hadm_id", "emar_id", "poe_id", "pharmacy_id"), entity_column="hadm_id",
    event_time="charttime", available_time="storetime",
    variable_column="medication", value_column="event_txt",
    datetime_columns=("charttime", "scheduletime", "storetime"),
    notes="eMAR was implemented during 2011 to 2013, so it is missing for earlier admissions.",
))
MIMIC_IV.add(spec(
    "emar_detail", LINKED, "Administration details; time comes from emar via emar_id.", module=_H,
    id_columns=("subject_id", "emar_id", "pharmacy_id"), entity_column="subject_id",
    variable_column="product_description", value_column="dose_given",
))
MIMIC_IV.add(spec(
    "poe", TIMED, "Provider order entry.", module=_H,
    id_columns=("poe_id", "subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="ordertime", variable_column="order_type", value_column="order_subtype",
    datetime_columns=("ordertime",),
    hindsight_columns=("order_status", "discontinued_by_poe_id"),
    notes="order_status and discontinued_by_poe_id reflect what happened after the order.",
))
MIMIC_IV.add(spec(
    "poe_detail", LINKED, "Order details; time comes from poe via poe_id.", module=_H,
    id_columns=("poe_id", "subject_id"), entity_column="subject_id",
    variable_column="field_name", value_column="field_value",
    proxy_text_columns=("field_value",),
    notes="Contains code status orders; see find_proxy_items().",
))
MIMIC_IV.add(spec(
    "omr", DATE_ONLY, "Online medical record measurements such as weight, height and blood pressure.", module=_H,
    id_columns=("subject_id",), entity_column="subject_id",
    event_time="chartdate", variable_column="result_name", value_column="result_value",
    datetime_columns=("chartdate",),
    availability_note="Mostly outpatient; day resolution only, so same-day values may postdate the prediction.",
))
MIMIC_IV.add(spec(
    "services", TIMED, "Clinical service changes.", module=_H,
    id_columns=("subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="transfertime", variable_column="curr_service",
    datetime_columns=("transfertime",),
))
for _name, _desc in (
    ("provider", "Provider identifiers."),
    ("d_hcpcs", "HCPCS dictionary."),
    ("d_icd_diagnoses", "ICD diagnosis dictionary."),
    ("d_icd_procedures", "ICD procedure dictionary."),
    ("d_labitems", "Laboratory item dictionary."),
):
    MIMIC_IV.add(spec(_name, DICTIONARY, _desc, module=_H))

# ------------------------------------------------------------------------ icu
MIMIC_IV.add(spec(
    "icustays", STATIC, "One row per ICU stay.", module=_I,
    id_columns=("subject_id", "hadm_id", "stay_id"), entity_column="stay_id",
    event_time="intime",
    datetime_columns=("intime", "outtime"),
    hindsight_columns=("outtime", "los", "last_careunit"),
    notes="los and outtime are only known when the patient leaves the unit.",
))
MIMIC_IV.add(spec(
    "chartevents", TIMED, "Charted observations in the ICU.", module=_I,
    id_columns=("subject_id", "hadm_id", "stay_id"), entity_column="stay_id",
    event_time="charttime", available_time="storetime",
    variable_column="itemid", value_column="valuenum",
    datetime_columns=("charttime", "storetime"),
    proxy_text_columns=("value",),
    availability_note="storetime is when staff entered or validated the value; device values may be "
                      "validated in batches. Contains code status items; see find_proxy_items().",
))
MIMIC_IV.add(spec(
    "datetimeevents", TIMED, "Charted date-valued observations.", module=_I,
    id_columns=("subject_id", "hadm_id", "stay_id"), entity_column="stay_id",
    event_time="charttime", available_time="storetime",
    variable_column="itemid", value_column="value",
    datetime_columns=("charttime", "storetime", "value"),
))
for _name, _desc in (
    ("inputevents", "Fluids and medications given in the ICU."),
    ("ingredientevents", "Ingredients of ICU inputs."),
):
    MIMIC_IV.add(spec(
        _name, TIMED, _desc, module=_I,
        id_columns=("subject_id", "hadm_id", "stay_id", "orderid", "linkorderid"), entity_column="stay_id",
        event_time="starttime", available_time="storetime", end_time="endtime",
        variable_column="itemid", value_column="amount",
        datetime_columns=("starttime", "endtime", "storetime"),
        hindsight_columns=("statusdescription",),
        availability_note=_INTERVAL_NOTE, available_time_alternatives=_INTERVAL_ALT,
        notes="amount and totalamount cover the whole interval up to endtime.",
    ))
MIMIC_IV.add(spec(
    "outputevents", TIMED, "Patient outputs such as urine.", module=_I,
    id_columns=("subject_id", "hadm_id", "stay_id"), entity_column="stay_id",
    event_time="charttime", available_time="storetime",
    variable_column="itemid", value_column="value",
    datetime_columns=("charttime", "storetime"),
))
MIMIC_IV.add(spec(
    "procedureevents", TIMED, "ICU procedures such as ventilation, lines and dialysis.", module=_I,
    id_columns=("subject_id", "hadm_id", "stay_id", "orderid", "linkorderid"), entity_column="stay_id",
    event_time="starttime", available_time="storetime", end_time="endtime",
    variable_column="itemid", value_column="value",
    datetime_columns=("starttime", "endtime", "storetime"),
    hindsight_columns=("statusdescription",),
    availability_note=_INTERVAL_NOTE, available_time_alternatives=_INTERVAL_ALT,
    notes="value is often a duration that runs to endtime.",
))
MIMIC_IV.add(spec("d_items", DICTIONARY, "ICU item dictionary.", module=_I))
MIMIC_IV.add(spec("caregiver", DICTIONARY, "Caregiver identifiers.", module=_I))

# ----------------------------------------------------------------------- note
MIMIC_IV.add(spec(
    "discharge", TIMED, "Discharge summaries (MIMIC-IV-Note).", module=_N,
    id_columns=("note_id", "subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="charttime", available_time="storetime",
    variable_column="note_type", value_column="text",
    datetime_columns=("charttime", "storetime"),
    hindsight_columns=("text",),
    availability_note="Written at the end of the admission and summarising all of it; for the same admission "
                      "the text is hindsight whatever the prediction time.",
))
MIMIC_IV.add(spec(
    "radiology", TIMED, "Radiology reports (MIMIC-IV-Note).", module=_N,
    id_columns=("note_id", "subject_id", "hadm_id"), entity_column="hadm_id",
    event_time="charttime", available_time="storetime",
    variable_column="note_type", value_column="text",
    datetime_columns=("charttime", "storetime"),
    availability_note="charttime is close to the examination; the report is available at storetime.",
))
