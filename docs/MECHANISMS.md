# Leakage mechanisms: detection and order of execution

Generated from `icu_leakage_check.mechanisms`. For each mechanism: the leakage types an audit should
raise, the checks that can raise them, the least evidence needed, and the order of execution of the
clean comparator and of the leaky variant. Each leaky variant changes a single step unless marked.

Detection rule (`mechanisms.detection`): a mechanism is detected when a fail or warn finding of an
expected leakage type is raised; the detection is classified by the least evidence basis among those
findings (data, then provenance, then declaration). Findings resting only on a declaration are
reported separately because the audit cannot verify them.

## E01: Patient overlap between training and test data

- Family: Split integrity; PROBAST+AI domain: Analysis
- Expected leakage types: ENTITY_OVERLAP
- Checks: entity_overlap, duplicate_records; least evidence: data
- Clean: group all records of a patient, then split patients into training, validation and test
- Leaky: split records (stays) at random, so repeat stays of a test patient can sit in training
- Checklist question: Were training and test sets split by patient, so that no patient contributes records to both?
- Variant E01b: row-level random split evaluated as reported (changes the test population)

## E02: Look-ahead: features use data recorded after the prediction time

- Family: Timing and event sequence; PROBAST+AI domain: Predictors
- Expected leakage types: FUTURE_EVENT
- Checks: event_timing, truncation_invariance; least evidence: provenance
- Clean: filter events at the prediction time on availability time, prorate running intervals
- Leaky: extend the feature horizon past the prediction time, all other settings unchanged (lookahead=)
- Checklist question: Is every feature computed only from data recorded up to the prediction time?
- Note: An experiment that also switches the time basis or interval policy is a combined perturbation.

## E03: Clinical-time filter ignoring when results became available

- Family: Timing and event sequence; PROBAST+AI domain: Predictors
- Expected leakage types: AVAILABILITY_LAG
- Checks: event_timing; least evidence: provenance
- Clean: filter on availability time
- Leaky: filter on clinical time (time_basis='event'), all other settings unchanged
- Checklist question: Is every feature restricted to results available (stored, verified or issued) by the prediction time, not only charted before it?

## E04: Full totals of intervals still running at the prediction time

- Family: Timing and event sequence; PROBAST+AI domain: Predictors
- Expected leakage types: INTERVAL_CROSSING
- Checks: event_timing; least evidence: provenance
- Clean: prorate amounts and durations of running intervals at the prediction time
- Leaky: keep full interval totals (interval_policy='keep'), all other settings unchanged
- Checklist question: Are infusions, ventilation and other interval records still running at the prediction time truncated or prorated?

## E05: Discharge fields and length of stay as predictors

- Family: Feature content and hindsight; PROBAST+AI domain: Predictors
- Expected leakage types: HINDSIGHT_VARIABLE, OUTCOME_ENCODING
- Checks: hindsight_features, single_feature_dominance; least evidence: data
- Clean: use only information available at the prediction time
- Leaky: add discharge time, discharge location and length of stay to the predictors
- Checklist question: Are length of stay, discharge information and other end-of-stay fields excluded from the predictors?

## E06: Observed-outcome column stored next to the predictors

- Family: Feature content and hindsight; PROBAST+AI domain: Predictors
- Expected leakage types: OUTCOME_ENCODING
- Checks: hindsight_features, single_feature_dominance; least evidence: data
- Clean: exclude columns that record the observed outcome
- Leaky: add an observed-outcome column (for example eICU-CRD apachePatientResult.actualhospitalmortality)
- Checklist question: Are observed-outcome fields (for example recorded hospital mortality in a severity table) excluded from the predictors? Predicted risk scores are first-day summaries, covered by E09.

## E07: Diagnoses not available at the prediction time

- Family: Feature content and hindsight; PROBAST+AI domain: Predictors
- Expected leakage types: UNDATED_SOURCE, HINDSIGHT_VARIABLE, FUTURE_EVENT
- Checks: hindsight_features, event_timing; least evidence: data
- Clean: use diagnoses entered by the prediction time (time-stamped sources) or codes of earlier encounters
- Leaky: add same-admission billing codes assigned after discharge, or diagnoses entered after the prediction time
- Checklist question: Are current-admission diagnoses used only when time-stamped at or before the prediction time, and are undated billing codes taken only from earlier admissions?
- Note: Time-stamped diagnoses entered before the prediction time (for example eICU-CRD diagnosis rows with diagnosisoffset at or before it) are legitimate current-admission predictors.

## E08: Care limitation and code status documented at any time

- Family: Feature content and hindsight; PROBAST+AI domain: Predictors
- Expected leakage types: OUTCOME_PROXY
- Checks: outcome_proxies, event_timing; least evidence: data
- Clean: restrict proxies to documentation before the prediction time and report them as deliberate predictors
- Leaky: use proxies documented at any time during the stay
- Checklist question: Are code status, care limitation and end-of-life documentation restricted to entries made before the prediction time, and is their use justified by the intended use?
- Variant E08b: proxies restricted to documentation before the prediction time (legitimate; review flag)

## E09: First-day summaries used before the first day ends

- Family: Feature content and hindsight; PROBAST+AI domain: Predictors
- Expected leakage types: FIRST_DAY_SUMMARY, COHORT_FUTURE_INFORMATION
- Checks: hindsight_features, eligibility_timing, cohort_selection; least evidence: provenance
- Clean: recompute summaries over the window ending at the prediction time
- Leaky: use first-day (24-hour) summaries in a model scored earlier
- Checklist question: Are severity scores and predicted risks used only when their measurement window ends by the prediction time?
- Variant E09b: early model on a cohort selected with information from the end of the first day

## E10: Instances already in the outcome at the prediction time

- Family: Cohort and label definition; PROBAST+AI domain: Outcome
- Expected leakage types: POST_OUTCOME_INSTANCE
- Checks: outcome_timing; least evidence: provenance
- Clean: exclude instances with the outcome at or before the prediction time (for AKI, prevalent AKI by the creatinine criteria on values available by then)
- Leaky: keep them as positives
- Checklist question: Were instances that already had the outcome at the prediction time excluded?
- Variant E10b: evaluated as reported (changes the test population)

## E11: Imputation and scaling fitted on all rows

- Family: Pipeline and evaluation; PROBAST+AI domain: Analysis
- Expected leakage types: PREPROCESSING_FIT
- Checks: preprocessing_fit; least evidence: provenance
- Clean: split; fit imputer and scaler on training rows inside a Pipeline
- Leaky: fit imputer and scaler on all rows; then split
- Checklist question: Were imputation, scaling and other preprocessing fitted on the training set only?

## E12: Feature selection on all rows

- Family: Pipeline and evaluation; PROBAST+AI domain: Analysis
- Expected leakage types: PREPROCESSING_FIT
- Checks: feature_selection, preprocessing_fit, declarations; least evidence: provenance
- Clean: split; rank features on training rows; select the top k
- Leaky: rank features on all rows; select the top k; then split
- Checklist question: Was feature selection performed on the training set only?
- Note: Verifiable from a fitted scikit-learn selector or a selection specification; otherwise declaration only.

## E13: Oversampling before the split

- Family: Pipeline and evaluation; PROBAST+AI domain: Analysis
- Expected leakage types: SYNTHETIC_IN_EVALUATION, DUPLICATE_RECORD
- Checks: synthetic_samples, duplicate_records; least evidence: data
- Clean: split; apply the same oversampling (same method, k and ratio) to the training rows only
- Leaky: oversample all rows; then split (synthetic rows reach the test set), or train on synthetic rows built with test patients and evaluate on real test rows
- Checklist question: Was resampling (for example SMOTE) applied inside the training set only, with the test set untouched?
- Variant E13b: synthetic rows kept in the test set, evaluated as reported

## E14: Decision threshold chosen on the test set

- Family: Pipeline and evaluation; PROBAST+AI domain: Analysis
- Expected leakage types: EVALUATION_REUSE
- Checks: threshold_selection, declarations; least evidence: provenance
- Clean: choose the threshold on the validation split
- Leaky: choose the threshold that is optimal on the test split
- Checklist question: Was the decision threshold chosen without the test set?

## E15: Hyperparameters or final model chosen on the test set

- Family: Pipeline and evaluation; PROBAST+AI domain: Analysis
- Expected leakage types: EVALUATION_REUSE
- Checks: model_selection, declarations; least evidence: provenance
- Clean: choose the configuration with the best validation score
- Leaky: choose the configuration with the best test score
- Checklist question: Were hyperparameters and the final model chosen without the test set?
- Note: Verifiable from a tuning log with validation and test scores; otherwise declaration only.

## E16: Temporal validation ordered by shifted dates

- Family: Split integrity; PROBAST+AI domain: Analysis
- Expected leakage types: SPLIT_ORDER
- Checks: temporal_order; least evidence: data
- Clean: order patients by the released calendar period
- Leaky: order patients by shifted admission dates
- Checklist question: If validation is called temporal, is it ordered by a calendar variable valid across patients (in MIMIC-IV, anchor_year_group), not by dates shifted per patient?

## E17: Internal data presented as external validation

- Family: Split integrity; PROBAST+AI domain: Analysis
- Expected leakage types: SITE_OVERLAP, DATASET_OVERLAP, ENTITY_OVERLAP
- Checks: site_overlap, entity_overlap, declarations; least evidence: data
- Clean: hold out complete sites or use a disjoint dataset
- Leaky: evaluate on a split that shares sites (or patients) with training and call it external
- Checklist question: If validation is called external, does the external set share no hospitals, patients or collection period with the development data (MIMIC-III and MIMIC-IV overlap in 2008 to 2012)?

## S01: Cohort restricted to instances whose outcome was recorded

- Family: Cohort and label definition; PROBAST+AI domain: Participants and data sources
- Expected leakage types: COHORT_OUTCOME_COMPLETENESS
- Checks: cohort_selection; least evidence: provenance
- Clean: define eligibility from information at the prediction time; handle missing outcomes as censored or by sensitivity analysis
- Leaky: exclude instances without a recorded outcome as if it were an eligibility criterion (not a single-step change)
- Checklist question: Are exclusions for a missing outcome reported separately from eligibility at the prediction time, and applied only to the analyses of that outcome?

## S02: Negative labels from incomplete ascertainment

- Family: Cohort and label definition; PROBAST+AI domain: Outcome
- Expected leakage types: LABEL_ASCERTAINMENT
- Checks: label_ascertainment; least evidence: provenance
- Clean: label only observed events and observed non-events; report the rest
- Leaky: count every instance without a recorded event as negative (not a single-step change)
- Checklist question: Are instances whose outcome window was not observed (no follow-up, no measurement) kept apart from observed negatives?
