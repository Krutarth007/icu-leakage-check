"""Timing specification for HL7 FHIR R4 resources, as flattened by the FHIR adapter.

FHIR makes the two clocks explicit for results: ``Observation.effective[x]``
and ``DiagnosticReport.effective[x]`` give the clinically relevant time, and
``issued`` gives the time the version was made available to providers. Other
resources carry one time, and billing resources (``Claim``,
``ExplanationOfBenefit``) are created after the service. The table and column
names below are those produced by
:func:`icu_leakage_check.adapters.fhir.flatten_fhir`, one table per resource
type in lower case.
"""

from __future__ import annotations

from .base import DOCUMENTED, STATIC, TIMED, DatasetSchema, spec

FHIR = DatasetSchema(
    name="fhir",
    title="HL7 FHIR R4 resources (flattened)",
    version="R4 (4.0.1)",
    verification=DOCUMENTED,
    time_kind="datetime",
    date_shift="none",
    time_origin="calendar datetimes, converted to UTC",
    patient_id="patient",
    encounter_id="encounter",
    stay_id=None,
    site_id="organization",
    aliases=("fhir", "fhir-r4", "fhir_r4", "hl7-fhir"),
    references=(
        "https://hl7.org/fhir/R4/observation.html",
        "https://hl7.org/fhir/R4/explanationofbenefit.html",
    ),
    notes=(
        "Observation.issued and DiagnosticReport.issued are availability times. Condition.recordedDate is the "
        "time a condition was recorded; encounter-diagnosis conditions and Claim or ExplanationOfBenefit "
        "diagnoses are typically finalised at or after discharge. Encounter.hospitalization.dischargeDisposition "
        "and Patient.deceased[x] are hindsight and outcome fields."
    ),
)

_E = ("id", "patient", "encounter")

FHIR.add(spec(
    "patient", STATIC, "Patient resources.",
    id_columns=("id", "patient", "organization"), entity_column="patient",
    outcome_columns=("deceased", "deceased_time"),
))
FHIR.add(spec(
    "encounter", STATIC, "Encounter resources.",
    id_columns=("id", "patient", "encounter", "organization"), entity_column="encounter",
    event_time="start_time",
    datetime_columns=("start_time", "end_time"),
    hindsight_columns=("end_time", "discharge_disposition", "length_minutes"),
))
FHIR.add(spec(
    "observation", TIMED, "Observation resources: vital signs, laboratory results, assessments.",
    id_columns=_E, entity_column="encounter",
    event_time="effective_time", available_time="issued", end_time="effective_end",
    variable_column="code", value_column="value",
    datetime_columns=("effective_time", "effective_end", "issued"),
    proxy_text_columns=("code_text", "value_text"),
    availability_note="issued is the time the result was made available to providers, usually after verification.",
))
FHIR.add(spec(
    "diagnosticreport", TIMED, "DiagnosticReport resources.",
    id_columns=_E, entity_column="encounter",
    event_time="effective_time", available_time="issued",
    variable_column="code", value_column="conclusion",
    datetime_columns=("effective_time", "issued"),
))
FHIR.add(spec(
    "condition", TIMED, "Condition resources (problem list items and encounter diagnoses).",
    id_columns=_E, entity_column="encounter",
    event_time="onset_time", available_time="recorded_time",
    variable_column="code", value_column="category",
    datetime_columns=("onset_time", "recorded_time", "abatement_time"),
    hindsight_columns=("abatement_time",),
    availability_note="recordedDate is when the condition was recorded; encounter diagnoses without it are "
                      "usually finalised at discharge.",
))
FHIR.add(spec(
    "medicationadministration", TIMED, "MedicationAdministration resources.",
    id_columns=_E, entity_column="encounter",
    event_time="effective_time", end_time="effective_end",
    variable_column="code", value_column="dose",
    datetime_columns=("effective_time", "effective_end"),
))
FHIR.add(spec(
    "medicationrequest", TIMED, "MedicationRequest resources.",
    id_columns=_E, entity_column="encounter",
    event_time="authored_time", available_time="authored_time",
    variable_column="code",
    datetime_columns=("authored_time",),
))
FHIR.add(spec(
    "procedure", TIMED, "Procedure resources.",
    id_columns=_E, entity_column="encounter",
    event_time="performed_time", end_time="performed_end",
    variable_column="code",
    datetime_columns=("performed_time", "performed_end"),
))
FHIR.add(spec(
    "claim", TIMED, "Claim resources.",
    id_columns=_E, entity_column="encounter",
    event_time="billable_start", available_time="created",
    variable_column="code",
    datetime_columns=("billable_start", "billable_end", "created"),
    availability_note="Claims are created after the service; their diagnoses are billing codes.",
))
FHIR.add(spec(
    "explanationofbenefit", TIMED, "ExplanationOfBenefit resources.",
    id_columns=_E, entity_column="encounter",
    event_time="billable_start", available_time="created",
    variable_column="code",
    datetime_columns=("billable_start", "billable_end", "created"),
    availability_note="Adjudicated after the claim; diagnoses are billing codes.",
))
