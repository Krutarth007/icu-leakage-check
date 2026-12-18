# Changelog

## 2.1.0 (2026-12-16)

Rule set 2.1 corrects one test; rule set 2.0 stays available, unchanged, with `ruleset="2.0"`.

* `audit()`, `audit_modes()` and `LeakageAudit` take `ruleset=` (`"2.1"`, the default, or `"2.0"`). Reports
  record the version and its SHA-256; `RULESETS`, `ruleset_hash(version=...)` and `rules_table(version=...)`
  expose each published rule set. Rule set 2.0 keeps its hash `0870835e...`.
* `synthetic_samples` (rule set 2.1): the segment test counts columns that tie in more than 5% of rows once,
  and requires its signal to be specific to the tested class, compared with the other class on the same
  columns at equal density. Rule set 2.0 raised false critical findings on clean MIMIC-IV pipelines from two
  summaries of hourly heart rate (`last`, `max`); see docs/RULESET.md. The evidence records the columns
  counted once and the other class's share. Evaluated on fresh injection-suite seeds 401 to 420.
* `run_suite()` and `Case.audit()` take `ruleset=`.

## 2.0.1 (2026-12-16)

Patch release. Results of 2.0.0 audits are unchanged except where 2.0.0 raised an error.

* `truncation_invariance` and `build_window_features` no longer fail when interval events are stored in
  compact float32 columns: running amounts are prorated in float64 (pandas 3 refuses to write prorated
  values into a float32 column; pandas 2 upcast with a warning). Regression test added.
* eICU-CRD registry: the `lab` availability note now follows the eICU-CRD documentation
  (`labresultoffset` = specimen drawn, `labresultrevisedoffset` = value entered, populated for virtually
  every row). Clocks and rules are unchanged; the eICU-CRD registry digest changes with the note.

## 2.0.0 (2026-12-15)

Version 2 generalises the package beyond MIMIC-IV and eICU-CRD, makes every result say what it
verified and on what evidence, and freezes the rules. Results of version 0.1.0 audits are reproducible
with version 2 except where noted under "Changed behaviour".

### Data sources

* Registries for MIMIC-III 1.4, MIMIC-IV-ED, AmsterdamUMCdb 1.0.2, HiRID 1.1.1, SICdb 1.0.8, the Zigong
  infection database 1.1, the OMOP CDM 5.4, MEDS and flattened HL7 FHIR R4 resources, alongside MIMIC-IV
  (now with the note module) and eICU-CRD. Eleven registries, 138 tables.
* Each registry records its version, verification status (`validated`, `documented`, `partial`), time
  representation (datetime, or offsets in minutes, seconds, milliseconds or hours, converted to minutes),
  how dates are shifted, which calendar variables are valid across patients, column aliases across
  releases, file aliases, fixed availability delays and notes on the limits of each clock.
* `load_schema()` reads a registry from JSON or YAML; `register_schema()`, `list_datasets()`,
  `clock_atlas()` and `DatasetSchema.digest()`; `icu-leakage-check schema-check` reports how a local copy
  of a database matches its registry.
* Adapters for MEDS (`read_meds_data`, `read_meds_labels`, `read_meds_splits`, `meds_task_table`, and
  the `meds` command) and FHIR R4 bulk exports and bundles (`read_fhir`, `events_from_fhir`).
* `read_table` reads folders of Parquet or CSV parts.

### Two clocks

* Every event row carries an `availability_basis`; `clock_manifest()` summarises it per source.
* `events_from_table(..., available_time=..., event_time=...)` overrides a registry clock and marks the
  affected rows as `override`.
* `build_window_features` and `select_events` accept `lookahead` (a leak isolated to one setting),
  `missing_availability` (`keep`, `exclude`, `lag`) with `assumed_lag`, and `exclude_sources`;
  `availability_sensitivity()` rebuilds features under each policy.
* `assign_availability()` sets availability for selected rows, for example billing-derived OMOP records.

### Labels and cohorts

* `kdigo_creatinine_aki()`: KDIGO creatinine AKI labels with every choice exposed and a per-instance
  ascertainment status; returns the observed-outcome and naive labels.
* `landmark_outcome()` and `ascertainment_summary()` for any time-to-event outcome.
* `CohortFlow`: eligibility steps with the time their information is known.

### Checks (16 to 20)

* New: `cohort_selection`, `label_ascertainment`, `feature_selection`, `model_selection`.
* `preprocessing_fit` also inspects variance filters and univariate feature selectors.
* `site_overlap` also fails shared sites when the split is described as `external`.
* `temporal_order` reads date shifting and calendar variables from the registry.
* `hindsight_features` recognises source qualifiers (`:prior`, `:at_index`) and defers features from
  time-stamped sources to `event_timing`.
* `event_timing` reports how many events rest on assumed availability and marks such passes as partial.
* New leakage types: `DATASET_OVERLAP`, `COHORT_OUTCOME_COMPLETENESS`, `LABEL_ASCERTAINMENT` (22 in all),
  grouped in five families: split integrity; timing and event sequence; feature content and hindsight;
  cohort and label definition; pipeline and evaluation.

### Results

* Every finding has an evidence basis (`data`, `provenance`, `declaration`); declared items are reported
  as "Declared (not verified)" and never count as verified.
* `AuditResult.coverage()`, `type_coverage()`, `verdict()`, the `check_counts` property and a per-check record of whether it
  ran, and why not.
* `mode` (`auto`, `table`, `provenance`, `full`) and `audit_modes()`; every result records its evidence
  tier and the inputs supplied and used.
* Frozen, versioned rule set (`rules.py`): every threshold in one place, hashed into every report; overrides
  are listed. `icu-leakage-check rules`.
* Audit cards (`to_card`, `--card`), `--fail-basis verified` for continuous integration.

### Mechanisms, checklist and injection suite

* `mechanisms`: seventeen leakage mechanisms (E01 to E17) and two cohort and label practices (S01, S02),
  each with expected leakage types, checks, least evidence and the clean and leaky order of execution;
  `detection()` scores an audit against a mechanism.
* `checklist`: the ICU-LEAK checklist, usable without the software, pre-filled from an audit.
* `benchmark`: an injection suite of a fully specified clean pipeline and single-change leaky variants;
  `icu-leakage-check benchmark`. Results on held-out seeds are in `docs/RULESET.md`.

### Changed behaviour

* `truncation_invariance` now prorates intervals running at the prediction time when it truncates the
  record. In 0.1.0 a correct prorating feature builder could fail this check.
* `synthetic_samples` tests each class against the other; in 0.1.0 it tested the smaller class only and
  could miss oversampling that left the classes exactly balanced. Its evidence keys changed from
  `minority_*` to `tested_class_*` and `reference_class_*`.
* A check that raises an exception is reported with status `error`, not `skipped`.
* The verdict separates verified findings from declared ones (see `docs/HOW_IT_WORKS.md`).
* MIMIC-IV `diagnoses_icd`: features mapped to this table are reported as undated sources
  (`UNDATED_SOURCE`) rather than as a hindsight column.
* `time_since_last` features on offset-time datasets are in hours, as on datetime datasets.
* Split labels `held_out`, `heldout` and `held-out` are read as test.
* `list_datasets()` reports `tables` (all) and `data_tables` (excluding dictionaries).
* `duplicate_records` evidence includes how often different training patients share a vector, and the
  message notes possible coincidence when matches are no more common than that; the decision is unchanged.
* Every date-time the package parses (registry tables, FHIR, MEDS, labels) is normalised to naive UTC
  nanoseconds, so stamps with and without fractional seconds or time zones mix safely under pandas 2.

No default threshold or pattern list changed value.

### Compatibility

* Tested on Python 3.9 with the oldest supported numpy 1.22, pandas 1.4 and scikit-learn 1.1, and on
  Python 3.13 with pandas 3.1, numpy 2.5 and scikit-learn 1.10; continuous integration covers Python 3.9
  to 3.13 on Linux, and Windows and macOS on 3.12.
* The injection suite builds logistic regression with `alpha = 1 / C` where scikit-learn 1.10 or later
  expects it, so results are the same on old and new versions.
* The core package needs only numpy, pandas and scikit-learn; reading MEDS or Parquet needs the `fast`
  extra, and the MEDS reader says so when pyarrow is missing.

## 0.1.0 (2026-10-15)

First release.

* 16 checks covering 19 leakage mechanisms across split integrity, timing, feature content and pipeline fitting.
* Timing registries for all 31 MIMIC-IV hosp and icu tables and all 31 eICU-CRD tables.
* Readers for compressed, plain, Parquet and nested-folder layouts, with filtered reading and Parquet conversion.
* Leakage-safe event selection and window features with availability-time filtering and interval prorating.
* Patient-, site- and calendar-based splitting helpers.
* Metrics with bootstrap and paired bootstrap intervals, and leaky-versus-clean impact tables.
* Text, Markdown, JSON and self-contained HTML reports; command line with CI exit codes.
