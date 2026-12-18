"""Timing specification for AmsterdamUMCdb (version 1.0.2).

All times are integers in milliseconds since the patient's first ICU
admission (``admittedat`` is zero for the first admission and positive for
readmissions). Canonical events convert them to minutes, so a 24-hour
prediction time for an admission is ``admittedat / 60000 + 1440``.
Measurements carry two clocks: ``measuredat`` (when the observation was made)
and ``registeredat`` (when it was stored), plus ``updatedat`` for later edits.
"""

from __future__ import annotations

from .base import DOCUMENTED, STATIC, TIMED, DatasetSchema, spec

AMSTERDAMUMCDB = DatasetSchema(
    name="amsterdamumcdb",
    title="Amsterdam University Medical Centers Database",
    version="1.0.2",
    verification=DOCUMENTED,
    time_kind="milliseconds",
    date_shift="relative",
    time_origin="first ICU admission of the patient (milliseconds; converted to minutes)",
    patient_id="patientid",
    encounter_id=None,
    stay_id="admissionid",
    site_id=None,
    calendar_columns=("admissionyeargroup",),
    aliases=("amsterdamumcdb", "aumcdb", "aumc", "amsterdam"),
    references=(
        "https://github.com/AmsterdamUMC/AmsterdamUMCdb/wiki",
        "https://doi.org/10.1097/CCM.0000000000004916",
    ),
    notes=(
        "Offsets are relative to the patient's first admission, not to each admission, so prediction times "
        "for readmissions must add admittedat. admissionyeargroup is the only calendar variable. "
        "destination 'Overleden' means the patient died; dateofdeath includes deaths after discharge."
    ),
)

_VAL = ("admissionid",)

AMSTERDAMUMCDB.add(spec(
    "admissions", STATIC, "One row per ICU or medium care admission with demographics.",
    id_columns=("patientid", "admissionid"), entity_column="admissionid",
    event_time="admittedat",
    hindsight_columns=("dischargedat", "lengthofstay", "destination"),
    outcome_columns=("dateofdeath",),
    calendar_columns=("admissionyeargroup",),
    notes="destination 'Overleden' (died) encodes the outcome; lengthofstay is in hours.",
))
AMSTERDAMUMCDB.add(spec(
    "numericitems", TIMED, "Numeric observations: vital signs, device data, laboratory results, outputs, scores.",
    id_columns=_VAL, entity_column="admissionid",
    event_time="measuredat", available_time="registeredat",
    variable_column="item", value_column="value",
    availability_note="registeredat is when the result was stored; for automatic laboratory results it equals "
                      "measuredat. updatedat records the last edit, which can be after the prediction time.",
))
AMSTERDAMUMCDB.add(spec(
    "listitems", TIMED, "Categorical observations chosen from lists.",
    id_columns=_VAL, entity_column="admissionid",
    event_time="measuredat", available_time="registeredat",
    variable_column="item", value_column="value",
    proxy_text_columns=("item", "value"),
))
AMSTERDAMUMCDB.add(spec(
    "freetextitems", TIMED, "Free-text observations.",
    id_columns=_VAL, entity_column="admissionid",
    event_time="measuredat", available_time="registeredat",
    variable_column="item", value_column="value",
    proxy_text_columns=("item", "value"),
))
AMSTERDAMUMCDB.add(spec(
    "drugitems", TIMED, "Medication orders, fluids, feeding and transfusions.",
    id_columns=("admissionid", "orderid"), entity_column="admissionid",
    event_time="start", end_time="stop",
    variable_column="item", value_column="administered",
    availability_note="No separate entry time; administered amounts cover the interval from start to stop "
                      "and must be prorated at the prediction time.",
))
AMSTERDAMUMCDB.add(spec(
    "procedureorderitems", TIMED, "Ordered procedures and tasks.",
    id_columns=("admissionid", "orderid"), entity_column="admissionid",
    event_time="registeredat", available_time="registeredat",
    variable_column="item",
))
AMSTERDAMUMCDB.add(spec(
    "processitems", TIMED, "Processes with a start and stop, such as lines, catheters and drains.",
    id_columns=_VAL, entity_column="admissionid",
    event_time="start", end_time="stop",
    variable_column="item", value_column="duration",
    hindsight_columns=("duration",),
    notes="duration covers the whole process, including time after the prediction time.",
))
