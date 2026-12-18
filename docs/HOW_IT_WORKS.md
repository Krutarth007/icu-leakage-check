# How the audit works

This page explains what the audit examines, how each family of checks decides, what "provenance"
means here, and how to read a result. The check-by-check reference is in [TAXONOMY.md](TAXONOMY.md).

## The question every check asks

A prediction model is meant to be used at a particular moment for a particular patient: at 24 hours
after unit admission, at triage, at the time a result is filed. Leakage is any route by which the model,
or its reported performance, uses information that would not exist at that moment or that ties the
evaluation data back to the data the model was built on. The audit asks one question in many forms:
*could this pipeline have produced this prediction, with this reported accuracy, using only what was
available at the moment of prediction?*

## Three kinds of input

**The prediction table** is what a model sees: one row per prediction instance with features, a label,
a split assignment, identifiers and a prediction time. Reviewers usually have this, or a description of
it. Several kinds of leakage leave a trace here: the same patient in training and test data, rows copied
or synthesised across splits, a feature named after the outcome, a feature that separates the label
almost perfectly, missingness that encodes the outcome, a "temporal" split ordered by dates that were
shifted per patient.

**Provenance** is the record of how the table was made. In this package it means any of:

* the event rows each feature was computed from, with both of their clocks (see below);
* which source table each feature came from;
* the function that turns events into features, so it can be rerun on a truncated record;
* the fitted preprocessing pipeline, feature selector, tuning log and decision threshold;
* outcome, eligibility and follow-up times, label ascertainment status and the cohort flow.

Most leakage that matters clinically, such as a laboratory value resulted after the prediction time,
leaves no trace in the prediction table. It can only be verified from provenance, which usually only the
developer holds.

**Declarations** are yes-or-no statements by the developer about practices that left no trace in either,
for example that the label was not used when imputing. The audit records them and reports them
separately. A declaration is never counted as verified.

Every finding carries its **evidence basis** (`data`, `provenance` or `declaration`) and every result
carries an **evidence tier**, the combination of inputs supplied. `mode="table"` limits an audit to the
prediction table, so a developer can see what a reviewer would be able to check, and `audit_modes()`
runs the same pipeline at each tier.

## The two clocks

Every clinical record has two times. The **clinical time** says when something happened: a sample was
drawn, an infusion started, a diagnosis was made. The **availability time** says when the record
existed in the database: the result was filed, the chart entry stored, the code assigned, the FHIR
resource issued. A value drawn at 23:00 and resulted at 01:30 is not available for a prediction made at
midnight, even though its clinical time is before it.

Each registry says, for every table, which column carries each clock. When a table has no second clock
the registry may record a fixed delay (SICdb hourly aggregates are stored one hour after their window
opens), a date resolution (values known only to the day are available at its end), the end of the
encounter (billing codes) or nothing at all. Every event row carries its `availability_basis`, so the
audit can report how much of a pass rests on recorded clocks and how much on assumptions:

| `availability_basis` | Meaning |
|---|---|
| `recorded` | the registry's availability column was present |
| `override` | the analyst chose another column for availability (recorded per row) |
| `date_resolution` | date-only value, available at the end of its day |
| `fixed_delay` | clinical time plus a documented delay |
| `window_end` | aggregate available at the end of its window |
| `encounter_end` | available only when the encounter closed (undated codes) |
| `record_start` | static data known when the record opens (age, sex) |
| `assumed` | no second clock: availability assumed equal to clinical time |
| `missing` | no time at all |

A timing check that passes with some `assumed` rows is reported as partially verified, and
`availability_sensitivity()` rebuilds the features under alternative assumptions.

## How each family decides

**Split integrity** compares identifiers, sites, feature vectors and dates across the splits. These
checks need only the table.

**Timing and event sequence** checks need provenance. `event_timing` compares every event that fed a
feature with the prediction time of its instance, on the availability clock: anything recorded after it,
charted before but available after it, or an interval still running at it, is counted per source and
per feature. `truncation_invariance` deletes everything after the prediction time from the raw events,
reruns the analyst's own feature function on a sample of instances, and compares: a feature built
correctly cannot change. This catches leakage the analyst's provenance table would not show, because it
tests the function rather than its record.

**Feature content and hindsight** checks look at what the features are. Some decisions use the registry
(a column of a static table that is only known at discharge, a first-day summary used before the first
day has ended, undated billing codes of the current admission); some use names and documented proxy
lists (code status, comfort care, palliative care), and some use the data (a feature that alone reaches
an AUROC of 0.98 on training rows, missingness that predicts the label). The name- and list-based checks
raise review flags: whether a flagged predictor belongs in a model depends on what it is for.

**Cohort and label definition** checks need times. A positive whose outcome happened before its
prediction time, an instance that only qualified after it, an exclusion based on how the stay ended,
and negatives whose outcome window was never observed are all counted. `CohortFlow` lets each
eligibility step say when its information is known, and `kdigo_creatinine_aki()` and
`landmark_outcome()` produce labels with an ascertainment status for each instance.

**Pipeline and evaluation** checks replay the analyst's choices. A fitted scaler, imputer, variance
filter or univariate selector is compared with the same object refitted on training rows and on all
rows; a top-k feature selection is rerun both ways; the tuning log shows whether the configuration was
chosen on the test split; the decision threshold is compared with the test-set optimum; evaluation rows
are tested for the signature of interpolating oversamplers.

## Reading a result

```python
result = audit(...)
print(result.summary())
```

The **verdict** is one of:

| Verdict | Meaning |
|---|---|
| Leakage detected | at least one failing finding of high or critical severity, verified from data or provenance |
| Review needed | other failing or warning findings verified from data or provenance |
| Review needed (declared practices only) | the only problems are declared ones |
| Incomplete: some checks raised errors | a check could not complete; see its record |
| No leakage detected by the checks that ran | as written: quote it with the coverage |

**Coverage** (`result.coverage()`) lists every check with whether it ran and, if not, the input it
lacked. **Type coverage** (`result.type_coverage()`) lists every leakage type as verified, partially
verified, declared or not verified. A result with five checks not run has not verified those five; a
report says so in its "Not verified" section.

**Metadata** records the package version, the rule set version and hash, any threshold overrides, the
registry used and its digest, the mode, the evidence tier and the inputs supplied and used. Two audits
with the same metadata applied the same rules.

## A worked example

The demo's leaky pipeline (`icu-leakage-check demo`) takes five shortcuts at once: it builds features
from the whole stay instead of the first 24 hours, filters events on clinical time instead of
availability time, includes the unit length of stay, fits its imputer, scaler and model on all rows,
and assigns stays to splits at random, so a patient's stays can fall on both sides. The audit, given the table, the provenance and the fitted pipeline, reports:

* `event_timing` (provenance): 37,148 events after the prediction time, 3,139 charted before it but
  resulted after it, and 636 infusion intervals crossing it;
* `hindsight_features` (provenance): `unit_los_hours` is known only at unit discharge;
* `preprocessing_fit` (provenance): the imputer's statistics and the scaler's means and variances match
  all rows, not training rows;
* `entity_overlap` (data): 125 patients appear in both training and test data.

Five checks did not run, because the pipeline supplied no feature function, selector, tuning log,
threshold or declarations, and the report lists them as not verified. Compared on the same test
patients, the leaky pipeline reports an AUROC of 0.998 and the clean pipeline 0.829.

## What the package is not

It is not a certificate. A clean result says that the checks that ran found nothing with the inputs they
were given and the rules in force. It does not establish that the model is safe, fair or useful, and it
does not replace the judgement of a clinician about whether a flagged predictor belongs in a model.
