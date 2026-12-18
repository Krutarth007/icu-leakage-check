# The frozen rule sets

Rule set **2.1** (the default), SHA-256 `a7e2c03d0d1dbcf64761d26a68207e67dbd7b0442f1f29b9f923f48ad4b125eb`.

Rule set **2.0**, SHA-256 `0870835e2dc986b9b726156e694ffea21d99e68fca365f12b2e9e271f3dcd6e2`, stays selectable with `ruleset="2.0"` and
reproduces 2.0 audits exactly. Rule set 2.1 adds two settings to one test (below); every other
threshold and pattern is the same.

The rule set is every threshold and pattern list the checks use: the thresholds below, the outcome,
hindsight and proxy name patterns and the proxy code list in `icu_leakage_check/schemas/codes.py`. Its
hash is written into every report. Thresholds can be changed per audit with
`options={"check_id.option": value}`; the report then lists the overrides and the hash changes.
Changing a default requires a new rule set version.

| threshold | default |
|---|---|
| duplicate_records.decimals | 6 |
| duplicate_records.min_non_null | 3 |
| duplicate_records.fail_fraction | 0.01 |
| event_timing.assumed_availability_note_fraction | 0.0 |
| truncation_invariance.sample_size | 2000 |
| truncation_invariance.random_state | 42 |
| truncation_invariance.max_changed_fraction | 0.0 |
| outcome_timing.min_gap_hours | 0.0 |
| outcome_proxies.max_levels | 200 |
| single_feature_dominance.critical_auroc | 0.98 |
| single_feature_dominance.high_auroc | 0.9 |
| single_feature_dominance.max_levels | 20 |
| single_feature_dominance.min_rows | 30 |
| missingness_proxy.high_auroc | 0.92 |
| missingness_proxy.warn_auroc | 0.8 |
| missingness_proxy.min_missing_fraction | 0.01 |
| preprocessing_fit.rtol | 1e-05 |
| preprocessing_fit.atol | 1e-08 |
| feature_selection.min_overlap_gain | 1 |
| model_selection.tolerance | 1e-09 |
| synthetic_samples.min_rows_per_column | 20 |
| synthetic_samples.integer_purity | 0.995 |
| synthetic_samples.min_fraction | 0.05 |
| synthetic_samples.max_queries | 300 |
| synthetic_samples.random_state | 0 |
| threshold_selection.tolerance | 1e-06 |
| label_ascertainment.warn_fraction | 0.01 |
| label_ascertainment.fail_fraction | 0.1 |
| synthetic_samples.segment_class_contrast | True |
| synthetic_samples.segment_max_tie_fraction | 0.05 |

## Changes in rule set 2.1

Rule set 2.1 changes only the segment test of `synthetic_samples`, which asks whether rows of one class
lie exactly between two neighbours of that class, the trace of interpolating oversamplers such as SMOTE.
On the clean reference pipelines of the MIMIC-IV study, rule set 2.0 raised a critical finding in every
audit. The test had run on the only two non-integer columns complete in the tested class,
`heart_rate__last` and `heart_rate__max`. These are equal whenever the last hourly value is the day's
maximum, so all such stays lie on one line, and 36% to 40% of deaths lay between two neighbours against
4% of survivors. Rounded clinical values also line up by chance in few dimensions, more often in a denser
(larger) class. The integer-value test of the same check found nothing (under 1% in every split).

* `synthetic_samples.segment_max_tie_fraction = 0.05`: a column equal to an earlier column in more than
  5% of the tested class's rows is counted once.
* `synthetic_samples.segment_class_contrast = True`: the share of tested-class rows between two neighbours
  must exceed five times the share in the other class plus 0.01 (the contrast the integer-value test
  already used), computed on the same columns with both pools subsampled to the same size.

A rule requiring at least three columns was tried and rejected: SMOTE from imbalanced-learn writes
synthetic rows back into integer-typed columns as whole numbers, so two continuous columns can be the only
evidence (unit test `test_smote_before_split_is_detected`).

## Changes from version 0.1.0

* No threshold or pattern used in version 0.1.0 changed value. New keys were added for new checks.
* `truncation_invariance` now prorates intervals still running at the prediction time when it builds
  the truncated record. Version 0.1.0 moved their end time without prorating the amount, which made a
  correct prorating feature builder look leaky. The check was not run in the 0.1.0 study audits.
* Exceptions inside a check are reported as `error`, not `skipped`.
* `hindsight_features` treats current-admission billing codes as undated sources and features from
  time-stamped sources (such as eICU-CRD diagnoses with an entry time) as timed, deferring their timing
  to `event_timing`; sources tagged `:prior` are never flagged.
* `temporal_order` takes date shifting and valid calendar variables from the registry instead of
  special-casing MIMIC-IV.
* `site_overlap` also fails shared sites when the split is described as `external`.
* `synthetic_samples` tests each class against the other (see the first evaluation run below).
* `duplicate_records` reports how often different training patients share a feature vector and, when
  matches across splits are no more common than that, says they may be coincidences of few or coarse
  features. This is context for the reader; the decision and its thresholds are unchanged, because
  records duplicated under new identifiers before the split raise that rate too.

## How development and evaluation were separated

Rule set 2.0 was developed on: the injected cases of the MIMIC-IV and eICU-CRD study (version 0.1.0),
the unit tests, and injection-suite seeds 5, 7, 11, 12. While the suite was
built on those seeds, its leaky variants were corrected so that each changes a single step, and the
truncation bug above was found and fixed; no threshold was changed.

**First evaluation run.** The rules were frozen and the suite was run on seeds 201 to
220, not used before. Every mechanism was detected in every case except E13 (oversampling
before the split) on seed 214, missed in both modes, and no clean pipeline raised a verified problem. The miss
had one cause: `synthetic_samples` chose the class to test by its row count, and on that seed oversampling had
left the two classes with exactly the same count, so the real class was tested. The check now tests each
class against the other; no threshold changed. Per-case results of that run are in
`benchmark_cases_run1.csv`. Because the fix was made after seeing that run, those seeds are no longer
unseen for this check.

**Second evaluation run.** After the fix the suite was run once on fresh seeds 301 to
320. The tables below come from that run (`benchmark_cases.csv`). E15 (configuration
chosen on the test split) has fewer cases when, for some seeds, the configuration with the best test score
is also the one with the best validation score, so the variant would not change anything and is not
generated.

**Third evaluation run (rule set 2.1).** Rule set 2.1 was made after inspecting the clean-control audits
of the MIMIC-IV study (see Changes in rule set 2.1). It was then run on the second run's seeds, where it
gave the same detection as rule set 2.0 in all 756 cases with no false alarm on the 40 clean pipelines
(`benchmark_cases_rules21_seeds301.csv`), and once on fresh seeds 401 to
420 (`benchmark_cases_rules21_seeds401.csv`, `benchmark_clean_rules21_seeds401.csv`).
On the fresh seeds E13 (oversampling before the split) was detected in all 20 cases in both modes, no
clean pipeline raised a verified problem, and in full mode every mechanism was detected in every case
except two variants that the injection did not change: E12 on seed 412 (selection on all rows chose the
same 25 features as selection on the training rows) and E15 on seed 418 (the configuration best on the
test split was also tied for best on validation). Both are missed identically under rule set 2.0.

What this shows: that the frozen rules recognise each mechanism as specified in the suite, on cohorts
and pipelines generated independently of the cases they were developed on, with every input supplied
(full) and with the prediction table only (table). What it does not show: accuracy on pipelines
written by other people, on other data, or for mechanisms specified differently.

### Detection on the evaluation seeds

| mechanism | mode | cases | detected | detected_verified | least_basis |
|---|---|---|---|---|---|
| E01 | full | 20 | 20 | 20 | data |
| E01 | table | 20 | 20 | 20 | data |
| E02 | full | 20 | 20 | 20 | provenance |
| E02 | table | 20 | 0 | 0 |  |
| E03 | full | 20 | 20 | 20 | provenance |
| E03 | table | 20 | 0 | 0 |  |
| E04 | full | 20 | 20 | 20 | provenance |
| E04 | table | 20 | 0 | 0 |  |
| E05 | full | 20 | 20 | 20 | provenance |
| E05 | table | 20 | 20 | 20 | data |
| E06 | full | 20 | 20 | 20 | data |
| E06 | table | 20 | 20 | 20 | data |
| E07 | full | 20 | 20 | 20 | provenance |
| E07 | table | 20 | 0 | 0 |  |
| E08 | full | 20 | 20 | 20 | data |
| E08 | table | 20 | 20 | 20 | data |
| E09 | full | 20 | 20 | 20 | provenance |
| E09 | table | 20 | 20 | 20 | data |
| E10 | full | 20 | 20 | 20 | provenance |
| E10 | table | 20 | 0 | 0 |  |
| E11 | full | 20 | 20 | 20 | provenance |
| E11 | table | 20 | 0 | 0 |  |
| E12 | full | 20 | 20 | 20 | provenance |
| E12 | table | 20 | 0 | 0 |  |
| E13 | full | 20 | 20 | 20 | data |
| E13 | table | 20 | 20 | 20 | data |
| E14 | full | 20 | 20 | 20 | provenance |
| E14 | table | 20 | 0 | 0 |  |
| E15 | full | 18 | 18 | 18 | provenance |
| E15 | table | 18 | 0 | 0 |  |
| E16 | full | 20 | 20 | 20 | data |
| E16 | table | 20 | 20 | 20 | data |
| E17 | full | 20 | 20 | 20 | data |
| E17 | table | 20 | 20 | 20 | data |
| S01 | full | 20 | 20 | 20 | provenance |
| S01 | table | 20 | 0 | 0 |  |
| S02 | full | 20 | 20 | 20 | provenance |
| S02 | table | 20 | 0 | 0 |  |

### Clean pipelines (negative controls)

| mode | pipelines | with_verified_false_alarm | checks_run | checks_total |
|---|---|---|---|---|
| full | 20 | 0 | 20.0 | 20 |
| table | 20 | 0 | 9.0 | 20 |
