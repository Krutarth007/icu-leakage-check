"""Timing specification for the Salzburg Intensive Care database (SICdb, version 1.0.x).

Times are offsets in seconds from the admission of the case; canonical events
convert them to minutes. ``cases.ICUOffset`` gives the time of the first
transfer to an intensive or intermediate care ward, which is later than the
case admission when surgery came first, so a prediction time anchored to ICU
admission is ``ICUOffset / 60 + minutes after ICU admission``.
"""

from __future__ import annotations

from .base import DICTIONARY, DOCUMENTED, STATIC, TIMED, UNTIMED, DatasetSchema, spec

SICDB = DatasetSchema(
    name="sicdb",
    title="Salzburg Intensive Care database",
    version="1.0.8",
    verification=DOCUMENTED,
    time_kind="seconds",
    date_shift="relative",
    time_origin="case admission (seconds; converted to minutes)",
    patient_id="patientid",
    encounter_id=None,
    stay_id="caseid",
    site_id=None,
    calendar_columns=("admissionyear",),
    aliases=("sicdb", "salzburg"),
    references=(
        "https://physionet.org/content/sicdb/",
        "https://www.sicdb.com/Documentation/SICdb_Documentation",
    ),
    notes=(
        "OffsetOfDeath counts deaths up to one year after admission, including later stays and deaths outside "
        "hospital, so it is not an in-hospital mortality label. Discharge fields of cases are known only at "
        "discharge. AdmissionYear is the only calendar variable."
    ),
)

SICDB.add(spec(
    "cases", STATIC, "One row per ICU admission with case details.",
    id_columns=("caseid", "patientid"), entity_column="caseid",
    hindsight_columns=(
        "timeofstay", "hospitaldischargetype", "hospitaldischargeday", "hospitalstaydays", "dischargeunit",
        "hoursofcrrt", "icd10main", "icd10maintext", "interventionstext",
    ),
    outcome_columns=("offsetofdeath", "dischargestate"),
    calendar_columns=("admissionyear",),
    notes=("TimeOfStay, discharge type, day and unit, HoursOfCRRT and the coded main diagnosis are known only "
           "at or after discharge. DischargeState is the ICU discharge status and encodes death."),
))
SICDB.add(spec(
    "laboratory", TIMED, "Laboratory results.",
    id_columns=("id", "caseid", "patientid"), entity_column="caseid",
    event_time="offset",
    variable_column="laboratoryid", value_column="laboratoryvalue",
    aliases={"laboratoryid": ("drugid", "laboratorytype")},
    availability_note="Only one time is recorded; result availability cannot be verified.",
))
SICDB.add(spec(
    "medication", TIMED, "Administered drugs; continuous infusions have an end offset.",
    id_columns=("id", "caseid"), entity_column="caseid",
    event_time="offset", end_time="offsetdrugend",
    variable_column="drugid", value_column="amount",
    availability_note="Boluses (IsSingleDose = 1) have OffsetDrugEnd set 60 seconds after Offset.",
))
SICDB.add(spec(
    "data_float_h", TIMED, "Hourly aggregates of signal data (minute values in rawdata).",
    id_columns=("caseid",), entity_column="caseid",
    event_time="offset",
    variable_column="dataid", value_column="val",
    availability_delay_minutes=60.0,
    availability_note="An hourly aggregate is complete only at the end of its hour, so availability is set "
                      "60 minutes after Offset.",
))
SICDB.add(spec(
    "data_range", TIMED, "Ranged data with a start and end offset.",
    id_columns=("id", "caseid"), entity_column="caseid",
    event_time="offset", end_time="offsetend",
    variable_column="dataid", value_column="data",
))
SICDB.add(spec(
    "data_ref", UNTIMED, "Nominal data per admission.",
    id_columns=("id", "caseid"), entity_column="caseid",
    variable_column="fieldid", value_column="refid",
    availability_note="No time is recorded; treat as known only at the end of the case unless documented otherwise.",
))
SICDB.add(spec(
    "unitlog", TIMED, "Unit admission and discharge log.",
    id_columns=("id", "caseid", "patientid"), entity_column="caseid",
    event_time="offset",
    variable_column="hospitalunit", value_column="logstate",
))
SICDB.add(spec("d_references", DICTIONARY, "Reference values, units and LOINC codes."))
