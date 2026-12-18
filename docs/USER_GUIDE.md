# icu-leakage-check user guide

This guide covers every input, output, check and option of `icu-leakage-check`. For a first look, start
with the [README](https://github.com/Krutarth007/icu-leakage-check#readme) and the
[tutorials](https://github.com/Krutarth007/icu-leakage-check/tree/main/tutorials).

**Contents:** [What goes in, what comes out](#what-goes-in-what-comes-out) ·
[Quick start on any dataset](#quick-start-on-any-dataset) · [Supported data sources](#supported-data-sources) ·
[Building features that cannot leak](#building-features-that-cannot-leak) · [Labels and cohorts](#labels-and-cohorts) ·
[The checks](#the-checks) · [Mechanisms, the checklist and the injection suite](#mechanisms-the-checklist-and-the-injection-suite) ·
[MEDS, FHIR and OMOP](#meds-fhir-and-omop) · [Command line and continuous integration](#command-line-and-continuous-integration) ·
[What the audit cannot do](#what-the-audit-cannot-do) · [Install](#install) · [Extending](#extending) · [Data use](#data-use)

## What goes in, what comes out

The audit takes a **prediction table**: one row per prediction instance with the features the model
sees, the label, the split assignment, identifiers and the prediction time. Everything else is
optional, and each optional input unlocks the checks that need it. Inputs come in three tiers:

| Tier | Inputs | Typical holder |
|---|---|---|
| **table** | feature table, identifiers, label, split, prediction time, calendar variable, stated validation design | what a reviewer usually receives |
| **provenance** | event rows each feature was built from, feature-to-source mapping, feature-building function, fitted preprocessing pipeline or selector, scores and threshold, tuning log, feature-selection specification, outcome and eligibility times, follow-up ends or label ascertainment, cohort flow | the developer |
| **declaration** | the analyst's yes-or-no statements about practices that left no trace in the inputs | the developer, signed off by governance |

The output is an `AuditResult` with:

* one **finding** per check (or per leakage type within a check), each with a status (`fail`, `warn`,
  `pass`, `skipped`, `error`), a severity, its **evidence basis** (`data`, `provenance` or
  `declaration`), the affected features and a recommended fix;
* one **coverage record** per check, saying whether it ran and, if not, which input was missing;
* a **type coverage** table saying, for each leakage type, whether it was verified from data or
  provenance, only declared, partially verified or not verified;
* **metadata**: package version, the frozen rule set version and SHA-256 hash, any threshold
  overrides, the registry and its digest, the audit mode and the evidence tier.

Results export to text, Markdown, HTML, JSON, a data frame and a one-page **audit card**.

`mode` restricts an audit to a tier, so the same pipeline can be audited as a reviewer would see it
and as its developer could document it:

```python
from icu_leakage_check import audit_modes

results = audit_modes(df, "died", "split", dataset="eicu", index_time="index_offset",
                      events=provenance, preprocessor=fitted_pipeline, declarations={...})
results["table"].summary()        # identifiers, label, split, prediction time only
results["provenance"].summary()   # plus provenance, without declarations
results["full"].summary()         # everything supplied
```

## Quick start on any dataset

```python
from icu_leakage_check import audit

result = audit(
    features,                    # one row per prediction instance
    label="died",
    split="split",               # train / valid / test (also: tuning, held_out, holdout ...)
    patient_id="patient_id",
    index_time="prediction_time",
)
print(result.summary())
result.coverage()                # which checks ran, and why the others did not
result.type_coverage()           # verified, partial, declared or not verified, per leakage type
result.to_html("leakage_report.html")
result.to_card("audit_card.md")
result.raise_for_problems("high", basis="verified")   # for tests and CI
```

## Supported data sources

Each registry records, for every table, the identifiers, the **clinical time** (when something
happened or was measured), the **availability time** (when it was stored, entered, resulted or issued),
interval end times, hindsight and outcome columns, first-day summaries and calendar variables.

| Registry | Time | Tables with a second clock | Verification |
|---|---|---|---|
| `mimic-iv` (hosp, icu, note) | shifted datetimes | 12 | validated |
| `eicu` | minutes from unit admission | 11 | validated |
| `mimic-iii` | shifted datetimes | 8 | documented |
| `mimic-iv-ed` | shifted datetimes | 0 | documented |
| `amsterdamumcdb` | milliseconds from first admission | 4 | documented |
| `hirid` | shifted datetimes | 2 | documented |
| `sicdb` | seconds from admission | 0 (hourly aggregates delayed 60 min) | documented |
| `zigong` | hours from hospital admission | 0 | partial |
| `omop` (CDM 5.4) | datetimes | 0 | documented |
| `meds` | datetimes | 0 | documented |
| `fhir` (R4) | datetimes | 6 (`issued`, `recordedDate`, `created`) | documented |

*Validated* registries were used end to end on the real databases in published work. *Documented*
registries were written from public documentation and are tested on simulated tables. *Partial*
means some column names could not be confirmed; the registry lists candidate names and
`icu-leakage-check schema-check --dataset zigong --root <folder>` reports which ones a local copy has.
Run `schema-check` once on any new copy of a database.

```bash
icu-leakage-check datasets                 # the table above
icu-leakage-check schema --atlas --out clocks.csv   # every table's two clocks
icu-leakage-check schema --dataset hirid
icu-leakage-check schema-check --dataset amsterdamumcdb --root /data/amsterdamumcdb
```

Any other source can be described in JSON and used by name:

```python
from icu_leakage_check import load_schema
load_schema("my_ehr.json")          # see docs/DATASETS.md for the format
audit(df, "y", "split", dataset="my-ehr", ...)
```

## Building features that cannot leak

```python
from icu_leakage_check import read_table, events_from_table, build_window_features, clock_manifest

lab = read_table(root, "lab", "eicu", filters={"patientunitstayid": cohort_ids})
events = events_from_table(lab, "lab", "eicu")          # knows which column is the result time
index = cohort[["patientunitstayid"]].rename(columns={"patientunitstayid": "entity_id"})
index["index_time"] = 1440                              # predict at 24 hours (minutes)

features, provenance = build_window_features(events, index, window=1440, return_provenance=True)
clock_manifest(events)       # per source: how many availability times were recorded or assumed
```

By default events are filtered on the time they became **available**, intervals still running at the
prediction time are prorated, date-only values count as available at the end of their day, and undated
billing codes are never used for the same encounter. Every event carries an `availability_basis`
(`recorded`, `override`, `date_resolution`, `fixed_delay`, `window_end`, `encounter_end`,
`record_start`, `assumed`, `missing`), so a pass can be reported as fully or partially verified.

Each setting can be changed on its own to build a leaky variant that differs in one respect only, for
measuring what a shortcut is worth:

| Setting | Leaky variant |
|---|---|
| `lookahead=1440` | features use data up to 24 h after the prediction time, nothing else changed |
| `time_basis="event"` | filter on clinical time and ignore when results became available |
| `interval_policy="keep"` | keep full totals of infusions still running |
| `cutoff="none"` | use the whole record |

Where a source has no second clock, `availability_sensitivity()` rebuilds the same features keeping
those events, excluding them, or delaying them by a fixed lag, a focused sensitivity analysis.
`events_from_table(..., available_time="starttime")` overrides the registry's availability column
(for example for MIMIC-IV infusion rates) and marks every affected row as `override`.

## Labels and cohorts

**Outcome ascertainment.** `kdigo_creatinine_aki()` labels incident acute kidney injury by the KDIGO
creatinine criteria with every choice as a parameter (baseline definition and look-back, absolute and
relative criteria, the clock used for prevalent-AKI exclusion, renal replacement therapy, units), and
returns an ascertainment status for each instance: `event`, `no_event_observed`, `no_event_censored`,
`no_event_unmeasured`, `competing_death` or an `ineligible_*` reason. It returns both the
observed-outcome label and the naive label that counts every non-event as negative, so the effect of
incomplete ascertainment can be measured. `landmark_outcome()` does the same for any time-to-event
outcome.

```python
from icu_leakage_check import kdigo_creatinine_aki, ascertainment_summary

labels = kdigo_creatinine_aki(creatinine_events, index, horizon_hours=48,
                              followup_end=discharge_or_death, death_times=death, rrt_events=rrt,
                              baseline="landmark_min", baseline_lookback_hours=168,
                              eligibility_clock="available")
ascertainment_summary(labels)
```

**Cohort flow.** `CohortFlow` records each eligibility step with *when its information is known*
(`baseline`, `at_prediction`, `administrative`, `outcome_completeness`, `after_prediction`) and the
outcomes it applies to. Its table is the usual cohort flow table with a "known at prediction time"
column; the `cohort_selection` check fails steps that use future information and flags steps that
restrict the cohort on outcome completeness, which must be reported apart from landmark eligibility.

## The checks

| Family | Check | Covers | Basis |
|---|---|---|---|
| Split integrity | `entity_overlap` | patient, admission or stay in more than one split | data |
| | `site_overlap` | sites reused in a split described as site-held-out or external | data |
| | `duplicate_records` | identical feature vectors in training and evaluation | data |
| | `temporal_order` | overlapping periods, or dates shifted per patient, in a split described as temporal | data |
| Timing and event sequence | `event_timing` | events after the prediction time, results not yet available, intervals crossing it, undated sources | provenance |
| | `truncation_invariance` | features that change when everything after the prediction time is deleted | provenance |
| Feature content and hindsight | `hindsight_features` | observed outcomes, discharge-time fields, undated billing sources, first-day summaries used too early | data or provenance |
| | `outcome_proxies` | code status, comfort care, palliative care and related documentation | data |
| | `single_feature_dominance` | features that copy or almost perfectly separate the label | data |
| | `missingness_proxy` | missingness patterns that encode the outcome | data |
| Cohort and label definition | `outcome_timing` | positives whose outcome had already happened | provenance |
| | `eligibility_timing` | rows that qualified only after their prediction time | provenance |
| | `cohort_selection` | eligibility steps using future information or outcome completeness | provenance |
| | `label_ascertainment` | negatives whose outcome window was not observed | provenance |
| Pipeline and evaluation | `preprocessing_fit` | scalers, imputers, variance filters and univariate selectors fitted on evaluation rows | provenance |
| | `feature_selection` | a top-k feature selection that reproduces on all rows but not on training rows | provenance |
| | `synthetic_samples` | SMOTE-style interpolated rows in evaluation data | data |
| | `model_selection` | a configuration chosen because it was best on the test split | provenance |
| | `threshold_selection` | a decision threshold equal to the test-set optimum | provenance |
| | `declarations` | practices declared by the analyst (recorded, not verified) | declaration |

`icu-leakage-check checks` lists them with their inputs; `icu-leakage-check taxonomy --full` gives
every leakage type with an example and a remedy. [`docs/HOW_IT_WORKS.md`](https://github.com/Krutarth007/icu-leakage-check/blob/main/docs/HOW_IT_WORKS.md)
explains how each check decides, with a worked example.

## Mechanisms, the checklist and the injection suite

`icu_leakage_check.mechanisms` catalogues seventeen leakage mechanisms (E01 to E17) and two cohort and
label practices (S01, S02). For each it records the expected leakage types, the checks that can detect
it, the least evidence needed and the clean and leaky order of execution
([`docs/MECHANISMS.md`](https://github.com/Krutarth007/icu-leakage-check/blob/main/docs/MECHANISMS.md)). `detection(result, "E07")` scores an audit against a
mechanism with a fixed rule and classifies the detection by the least evidence basis.

The **ICU-LEAK checklist** turns each mechanism into a yes-or-no question for authors, reviewers and
governance teams. It is a separate artefact from the software: it can be answered for any model,
including proprietary models nobody outside the developer can run the audit on. `checklist(result)`
pre-fills what an audit verified; items are not ranked.

```bash
icu-leakage-check checklist --out icu_leak_checklist.md
icu-leakage-check benchmark --seeds 201,202,203
```

The **injection suite** (`icu_leakage_check.benchmark`) generates an ICU-like cohort from a seed, builds
a fully specified clean pipeline that supplies every input (so all 20 checks run on the negative
control) and derives one leaky variant per mechanism, each changing a single step. The rules were
frozen before the suite was run on seeds not used in development. On the final 20 held-out seeds, every
mechanism was detected in every case with full inputs, the eight mechanisms that leave a trace in the
prediction table were detected from the table alone, and no clean pipeline raised a verified problem.
[`docs/RULESET.md`](https://github.com/Krutarth007/icu-leakage-check/blob/main/docs/RULESET.md) reports both evaluation runs, including the one miss in the first
run and the fix it led to, and says what such an evaluation can and cannot show.

## MEDS, FHIR and OMOP

```python
from icu_leakage_check.adapters import read_meds_data, read_meds_labels, read_meds_splits, meds_task_table
data = read_meds_data("MEDS_DIR"); labels = read_meds_labels("MEDS_DIR/labels/mortality")
table, prov = meds_task_table(data, labels, read_meds_splits("MEDS_DIR"), window_hours=24)
```

```bash
icu-leakage-check meds --root MEDS_DIR --labels MEDS_DIR/labels/mortality --window-hours 24 --card card.md
```

```python
from icu_leakage_check.adapters import events_from_fhir
events = events_from_fhir("bulk_export/")     # .ndjson or Bundle .json; Observation.issued is the second clock
```

OMOP tables go through `events_from_table(df, "measurement", "omop")`. Billing-derived OMOP conditions
are often dated to the visit start although coded after discharge; use `assign_availability()` to give
them the visit end.

## Command line and continuous integration

```bash
icu-leakage-check audit --data features.parquet --label died --split split --dataset eicu \
    --index-time index_offset --html report.html --card card.md --fail-on high --fail-basis verified
```

The exit code is `1` when a finding reaches the `--fail-on` severity (optionally only findings verified
from data or provenance), so the audit can gate a model release:

```yaml
- run: pip install icu-leakage-check
- run: icu-leakage-check audit --config audit.json --fail-on high --fail-basis verified
```

Other commands: `scan`, `datasets`, `schema`, `schema-check`, `locate`, `convert`, `taxonomy`,
`checks`, `rules`, `mechanisms`, `checklist`, `benchmark`, `meds`, `demo`.

## What the audit cannot do

* **It verifies only what it is given.** A check that did not run verified nothing; reports list such
  checks under "Not verified", and a clean result should always be quoted with its coverage.
* **Declarations are not evidence.** They are recorded and reported separately, never as verified.
* **Availability times are database proxies.** A storage or entry time shows when a value was stored,
  not when a clinician saw it. Sources without a second clock are marked as assumed, and passes that
  depend on them are reported as partial.
* **Heuristic checks need judgement.** Name patterns, proxy lists and univariate thresholds raise
  review flags; whether a flagged predictor belongs in a model depends on its intended use.
* **Detection was evaluated on known cases.** The study cases and the injection suite measure whether
  the audit recognises each mechanism as specified; accuracy on arbitrary pipelines needs independent
  evaluation.
* **A card is not a certificate** of clinical safety or regulatory compliance.

## Install

```bash
pip install icu-leakage-check            # numpy, pandas, scikit-learn only
pip install "icu-leakage-check[fast]"    # adds duckdb and pyarrow for very large tables and Parquet
pip install "icu-leakage-check[all]"     # also PyYAML for YAML registries
```

From a clone: `pip install -e ".[dev]"` then `pytest`. The core package has no compiled dependencies of
its own, runs on older laptops, and never sends data anywhere.

## Extending

```python
from icu_leakage_check import Check, register
from icu_leakage_check.findings import Severity, Status

@register
class NoNightShiftFeature(Check):
    check_id = "no_night_shift"
    leakage_type = "HINDSIGHT_VARIABLE"
    title = "Example custom rule"
    family = "Feature content and hindsight"
    covers = ("HINDSIGHT_VARIABLE",)

    def run(self, ctx):
        bad = [c for c in ctx.feature_columns if c.endswith("_night")]
        if bad:
            return [self.finding(Status.WARN, Severity.LOW, "Night-shift features present.", affected=bad)]
        return [self.passed("No night-shift features.")]
```

## Data use

MIMIC, eICU-CRD, HiRID, SICdb, the Zigong database and AmsterdamUMCdb are credentialed datasets. Keep
them on your own machine, never commit them or patient-level outputs to a repository, and follow each
data use agreement. The open demo versions on PhysioNet are suitable for tutorials and tests.
