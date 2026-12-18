"""Timing specification for HiRID (version 1.1.1), raw and pre-processed stages.

Raw observations carry two clocks: ``datetime`` (when the value was measured)
and ``entertime`` (when it was entered). Pharma records carry ``givenat`` and
``enteredentryat``. The pre-processed merged and imputed stages keep only one
time per row, so availability cannot be verified on them. Admission dates are
shifted by a random offset per admission into 2100 to 2200, preserving time of
day, day of week and season.
"""

from __future__ import annotations

from .base import DOCUMENTED, STATIC, TIMED, DatasetSchema, spec

HIRID = DatasetSchema(
    name="hirid",
    title="HiRID, a high time-resolution ICU dataset",
    version="1.1.1",
    verification=DOCUMENTED,
    time_kind="datetime",
    date_shift="per_patient",
    time_origin="calendar datetimes shifted per admission into 2100 to 2200",
    patient_id="patientid",
    encounter_id=None,
    stay_id="patientid",
    site_id=None,
    aliases=("hirid", "hi-rid"),
    references=(
        "https://physionet.org/content/hirid/",
        "https://doi.org/10.1038/s41591-020-0789-4",
    ),
    notes=(
        "patientid identifies an admission. Dates are shifted per admission, so temporal validation across "
        "admissions cannot use absolute dates. The first record of cumulative variables can be stamped at "
        "noon by default, before admission. Pre-processed stages drop the entry time."
    ),
)

HIRID.add(spec(
    "general_table", STATIC, "One row per admission: admission time, sex, age and discharge status.",
    id_columns=("patientid",), entity_column="patientid",
    event_time="admissiontime",
    datetime_columns=("admissiontime",),
    outcome_columns=("discharge_status",),
    file_aliases=("general", "general_table"),
))
HIRID.add(spec(
    "observation_tables", TIMED, "Raw observations: vital signs, laboratory values, device settings.",
    id_columns=("patientid",), entity_column="patientid",
    event_time="datetime", available_time="entertime",
    variable_column="variableid", value_column="value",
    datetime_columns=("datetime", "entertime"),
    file_aliases=("observations", "observation_tables"),
    availability_note="entertime is when the value was entered; laboratory values can be entered hours after datetime.",
))
HIRID.add(spec(
    "pharma_records", TIMED, "Raw medication administrations.",
    id_columns=("patientid", "infusionid"), entity_column="patientid",
    event_time="givenat", available_time="enteredentryat",
    variable_column="pharmaid", value_column="givendose",
    datetime_columns=("givenat", "enteredentryat"),
    hindsight_columns=("cumulativedose", "cumulfluidamount_calc"),
    file_aliases=("pharma", "pharma_records"),
    notes="cumulative columns accumulate over the infusion and include later administrations.",
))
HIRID.add(spec(
    "merged_stage", TIMED, "Pre-processed variables merged on a fixed time grid.",
    id_columns=("patientid",), entity_column="patientid",
    event_time="datetime",
    wide_value_columns=("*",),
    datetime_columns=("datetime",),
    file_aliases=("merged_stage", "merged"),
    availability_note="One time per row; entry times of the raw data are lost, so availability is assumed.",
))
HIRID.add(spec(
    "imputed_stage", TIMED, "Pre-processed variables on a fixed grid after imputation.",
    id_columns=("patientid",), entity_column="patientid",
    event_time="datetime",
    wide_value_columns=("*",),
    datetime_columns=("datetime",),
    file_aliases=("imputed_stage", "imputed"),
    availability_note="Imputation can carry values forward or backward; backward filling uses future values.",
))
