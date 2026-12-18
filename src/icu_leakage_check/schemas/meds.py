"""Timing specification for the Medical Event Data Standard (MEDS).

MEDS stores one row per event (``subject_id``, ``time``, ``code``,
``numeric_value``, ``text_value``), subject-level splits in
``metadata/subject_splits.parquet`` and prediction tasks as label files with a
``prediction_time``. It carries a single time per event, so whether ``time``
is a clinical or a storage time depends on the extraction pipeline that built
the dataset; codes such as billing diagnoses are usually placed at the
discharge time of their encounter. Rows with a null ``time`` are static and
are treated as known throughout the record. See
:mod:`icu_leakage_check.adapters.meds` to read a MEDS dataset and audit it.
"""

from __future__ import annotations

from .base import DICTIONARY, DOCUMENTED, STATIC, TIMED, DatasetSchema, spec

MEDS = DatasetSchema(
    name="meds",
    title="Medical Event Data Standard",
    version="0.3 and later",
    verification=DOCUMENTED,
    time_kind="datetime",
    date_shift="none",
    time_origin="as produced by the extraction pipeline",
    patient_id="subject_id",
    encounter_id=None,
    stay_id=None,
    site_id=None,
    modules=("data", "metadata", "labels"),
    aliases=("meds", "medical-event-data-standard"),
    references=(
        "https://medical-event-data-standard.github.io/",
        "https://pypi.org/project/meds/",
    ),
    notes=(
        "Splits are named train, tuning and held_out. Label files hold subject_id, prediction_time and one "
        "of boolean_value, integer_value, float_value or categorical_value; data may be used only up to "
        "prediction_time. The MEDS_DEATH code marks death."
    ),
)

MEDS.add(spec(
    "data", TIMED, "Event rows, sharded by split.",
    id_columns=("subject_id",), entity_column="subject_id",
    event_time="time",
    variable_column="code", value_column="numeric_value",
    datetime_columns=("time",),
    proxy_text_columns=("code", "text_value"),
    availability_note="One time per event; whether it is the clinical or storage time depends on the ETL.",
))
MEDS.add(spec(
    "labels", STATIC, "Prediction tasks: subject, prediction time and label value.",
    id_columns=("subject_id",), entity_column="subject_id",
    event_time="prediction_time",
    datetime_columns=("prediction_time",),
    outcome_columns=("boolean_value", "integer_value", "float_value", "categorical_value"),
))
MEDS.add(spec(
    "subject_splits", STATIC, "Split of each subject.",
    id_columns=("subject_id",), entity_column="subject_id",
))
MEDS.add(spec("codes", DICTIONARY, "Code descriptions and parent codes."))
