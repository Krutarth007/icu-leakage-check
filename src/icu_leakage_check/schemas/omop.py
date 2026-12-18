"""Timing specification for the OMOP Common Data Model (version 5.4).

OMOP records a clinical date or datetime for each row but no storage or
result time. Two features of the model matter for leakage:

* Rows derived from billing or claims often carry the visit start date even
  though the codes were assigned after discharge. ``*_type_concept_id``
  identifies the provenance of each row (EHR, billing, claim, registry) and
  should be used to give billing-derived rows the visit end as their
  availability time (see :func:`icu_leakage_check.events.assign_availability`).
* Derived tables (eras, observation periods) summarise the whole record, so
  their end dates and counts include information after any prediction time.
"""

from __future__ import annotations

from .base import DOCUMENTED, STATIC, TIMED, UNTIMED, DatasetSchema, spec

OMOP = DatasetSchema(
    name="omop",
    title="OMOP Common Data Model",
    version="5.4",
    verification=DOCUMENTED,
    time_kind="datetime",
    date_shift="none",
    time_origin="calendar datetimes (source-specific shifting may apply)",
    patient_id="person_id",
    encounter_id="visit_occurrence_id",
    stay_id="visit_detail_id",
    site_id="care_site_id",
    aliases=("omop", "omop-cdm", "omop_cdm", "ohdsi"),
    references=("https://ohdsi.github.io/CommonDataModel/cdm54.html",),
    notes=(
        "Date-only fields are treated as available at the end of their day. Billing-derived diagnoses and "
        "procedures may be dated to the visit start although coded after discharge; check *_type_concept_id. "
        "observation_period_end_date marks the end of data capture and must not define eligibility or features."
    ),
)

_P = ("person_id",)
_V = ("person_id", "visit_occurrence_id", "visit_detail_id", "provider_id")

OMOP.add(spec(
    "person", STATIC, "One row per person.",
    id_columns=_P + ("location_id", "provider_id", "care_site_id"), entity_column="person_id",
    datetime_columns=("birth_datetime",),
))
OMOP.add(spec(
    "observation_period", STATIC, "Periods of data capture.",
    id_columns=_P + ("observation_period_id",), entity_column="person_id",
    event_time="observation_period_start_date",
    datetime_columns=("observation_period_start_date", "observation_period_end_date"),
    hindsight_columns=("observation_period_end_date",),
    notes="Requiring follow-up to the end of the period selects patients by their future.",
))
OMOP.add(spec(
    "visit_occurrence", STATIC, "Encounters.",
    id_columns=_P + ("visit_occurrence_id", "care_site_id", "provider_id", "preceding_visit_occurrence_id"),
    entity_column="visit_occurrence_id",
    event_time="visit_start_datetime", event_time_fallback="visit_start_date",
    datetime_columns=("visit_start_date", "visit_start_datetime", "visit_end_date", "visit_end_datetime"),
    hindsight_columns=("visit_end_date", "visit_end_datetime", "discharged_to_concept_id", "discharged_to_source_value"),
))
OMOP.add(spec(
    "visit_detail", STATIC, "Parts of an encounter, such as ICU stays.",
    id_columns=_P + ("visit_detail_id", "visit_occurrence_id", "care_site_id", "provider_id"),
    entity_column="visit_detail_id",
    event_time="visit_detail_start_datetime", event_time_fallback="visit_detail_start_date",
    datetime_columns=("visit_detail_start_date", "visit_detail_start_datetime",
                      "visit_detail_end_date", "visit_detail_end_datetime"),
    hindsight_columns=("visit_detail_end_date", "visit_detail_end_datetime", "discharged_to_concept_id"),
))
OMOP.add(spec(
    "condition_occurrence", TIMED, "Conditions from problem lists, encounter diagnoses, billing and claims.",
    id_columns=_V + ("condition_occurrence_id",), entity_column="visit_occurrence_id",
    event_time="condition_start_datetime", event_time_fallback="condition_start_date",
    end_time="condition_end_datetime",
    variable_column="condition_concept_id", code_columns=("condition_source_value",),
    datetime_columns=("condition_start_date", "condition_start_datetime", "condition_end_date", "condition_end_datetime"),
    hindsight_columns=("condition_end_date", "condition_end_datetime", "stop_reason"),
    availability_note="The start date is a clinical or assigned date, not an entry time. Billing-derived rows "
                      "(see condition_type_concept_id) are often dated to the visit start but coded after discharge.",
))
OMOP.add(spec(
    "drug_exposure", TIMED, "Drug orders, dispensings and administrations.",
    id_columns=_V + ("drug_exposure_id",), entity_column="visit_occurrence_id",
    event_time="drug_exposure_start_datetime", event_time_fallback="drug_exposure_start_date",
    end_time="drug_exposure_end_datetime",
    variable_column="drug_concept_id", value_column="quantity",
    datetime_columns=("drug_exposure_start_date", "drug_exposure_start_datetime",
                      "drug_exposure_end_date", "drug_exposure_end_datetime", "verbatim_end_date"),
    hindsight_columns=("verbatim_end_date", "stop_reason"),
))
OMOP.add(spec(
    "procedure_occurrence", TIMED, "Procedures.",
    id_columns=_V + ("procedure_occurrence_id",), entity_column="visit_occurrence_id",
    event_time="procedure_datetime", event_time_fallback="procedure_date",
    end_time="procedure_end_datetime",
    variable_column="procedure_concept_id", code_columns=("procedure_source_value",),
    datetime_columns=("procedure_date", "procedure_datetime", "procedure_end_date", "procedure_end_datetime"),
    availability_note="Billing-derived procedures may be coded after discharge; check procedure_type_concept_id.",
))
OMOP.add(spec(
    "device_exposure", TIMED, "Devices.",
    id_columns=_V + ("device_exposure_id",), entity_column="visit_occurrence_id",
    event_time="device_exposure_start_datetime", event_time_fallback="device_exposure_start_date",
    end_time="device_exposure_end_datetime",
    variable_column="device_concept_id", value_column="quantity",
    datetime_columns=("device_exposure_start_date", "device_exposure_start_datetime",
                      "device_exposure_end_date", "device_exposure_end_datetime"),
))
OMOP.add(spec(
    "measurement", TIMED, "Laboratory results and other measurements.",
    id_columns=_V + ("measurement_id",), entity_column="visit_occurrence_id",
    event_time="measurement_datetime", event_time_fallback="measurement_date",
    variable_column="measurement_concept_id", value_column="value_as_number",
    datetime_columns=("measurement_date", "measurement_datetime"),
    availability_note="No result time is recorded; availability is assumed equal to the measurement time.",
))
OMOP.add(spec(
    "observation", TIMED, "Clinical facts not recorded elsewhere, including some care preferences.",
    id_columns=_V + ("observation_id",), entity_column="visit_occurrence_id",
    event_time="observation_datetime", event_time_fallback="observation_date",
    variable_column="observation_concept_id", value_column="value_as_number",
    datetime_columns=("observation_date", "observation_datetime"),
    proxy_text_columns=("value_as_string", "observation_source_value"),
))
OMOP.add(spec(
    "note", TIMED, "Clinical notes.",
    id_columns=_V + ("note_id",), entity_column="visit_occurrence_id",
    event_time="note_datetime", event_time_fallback="note_date",
    variable_column="note_type_concept_id", value_column="note_text",
    datetime_columns=("note_date", "note_datetime"),
    proxy_text_columns=("note_title", "note_text"),
    availability_note="Discharge summaries are dated near discharge and summarise the stay.",
))
OMOP.add(spec(
    "specimen", TIMED, "Specimens.",
    id_columns=_P + ("specimen_id",), entity_column="person_id",
    event_time="specimen_datetime", event_time_fallback="specimen_date",
    variable_column="specimen_concept_id",
    datetime_columns=("specimen_date", "specimen_datetime"),
))
OMOP.add(spec(
    "death", STATIC, "Deaths.",
    id_columns=_P, entity_column="person_id",
    datetime_columns=("death_date", "death_datetime"),
    outcome_columns=("death_date", "death_datetime", "death_type_concept_id", "cause_concept_id",
                     "cause_source_value", "cause_source_concept_id"),
))
OMOP.add(spec(
    "condition_era", TIMED, "Derived spans of continuous conditions.",
    id_columns=_P + ("condition_era_id",), entity_column="person_id",
    event_time="condition_era_start_date",
    variable_column="condition_concept_id",
    datetime_columns=("condition_era_start_date", "condition_era_end_date"),
    hindsight_columns=("condition_era_end_date", "condition_occurrence_count"),
    notes="Eras are derived from the whole record; end dates and counts include later events.",
))
OMOP.add(spec(
    "drug_era", TIMED, "Derived spans of continuous drug exposure.",
    id_columns=_P + ("drug_era_id",), entity_column="person_id",
    event_time="drug_era_start_date",
    variable_column="drug_concept_id",
    datetime_columns=("drug_era_start_date", "drug_era_end_date"),
    hindsight_columns=("drug_era_end_date", "drug_exposure_count", "gap_days"),
    notes="Eras are derived from the whole record; end dates and counts include later events.",
))
OMOP.add(spec(
    "cost", UNTIMED, "Costs and charges.",
    id_columns=("cost_id", "cost_event_id"), entity_column="cost_event_id",
    availability_note="Costs and paid amounts are settled after the encounter.",
))
