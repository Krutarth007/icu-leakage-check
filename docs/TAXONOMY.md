# Leakage taxonomy

Generated from `icu_leakage_check.taxonomy`. Every finding carries one of these codes.

## Split integrity

The evaluation data must be independent of the training data. Repeat stays of the same patient, shared hospitals in a claimed external set, duplicated rows and periods that overlap in a claimed temporal split all let the model be scored on data it has effectively seen.

### `ENTITY_OVERLAP`: Entity overlap across splits

The same patient, encounter or unit stay contributes records to more than one split, so the model is evaluated on people it has already seen.

*Example:* Random row-level split of ICU stays when patients have repeat admissions.

*Remedy:* Split at the patient level (or higher) and keep all of a patient's records in one split.

### `DUPLICATE_RECORD`: Duplicate records across splits

Identical feature vectors appear in both training and evaluation data, which rewards memorisation rather than generalisation.

*Example:* Random oversampling or record duplication performed before splitting.

*Remedy:* De-duplicate before splitting and resample only inside the training split.

### `SITE_OVERLAP`: Site overlap in a claimed external validation

Hospitals or units used for training also appear in data presented as external.

*Example:* Hospital-held-out evaluation in a multi-centre database that reuses hospitals.

*Remedy:* Hold out complete sites and verify the site identifiers are disjoint.

### `DATASET_OVERLAP`: Overlapping datasets presented as external

A validation dataset described as external shares patients, admissions or a collection period with the development data.

*Example:* Developing on MIMIC-III and validating on MIMIC-IV, whose 2008 to 2012 admissions overlap.

*Remedy:* Remove the overlapping period or patients, or describe the validation as internal.

### `SPLIT_ORDER`: Temporal order violation

A split presented as temporal validation trains on data that is later than, or concurrent with, the evaluation period, or is ordered by dates that do not reflect calendar time.

*Example:* Temporal validation in a database whose dates are shifted per patient.

*Remedy:* Order by a calendar variable that is valid across patients and keep periods disjoint.

## Timing and event sequence

Clinical records carry two clocks: when something happened or was measured, and when it was stored and could be seen. A value is usable at the prediction time only if it was available by then. Look-ahead windows, results filtered on specimen time, totals of infusions still running and undated sources all break this rule.

### `FUTURE_EVENT`: Information recorded after the prediction time

Features are computed from measurements, orders or notes whose clinical time is later than the moment the prediction is supposed to be made.

*Example:* Using the maximum creatinine over the whole ICU stay in a 24-hour model.

*Remedy:* Restrict every feature to events at or before the prediction time.

### `AVAILABILITY_LAG`: Charted before but not available at prediction time

An event is time-stamped before the prediction time but was stored, verified or resulted afterwards, so it could not have been used in real time.

*Example:* A blood sample drawn at 10:00 whose result was stored at 14:00, used by a model scored at 12:00.

*Remedy:* Filter on the storage, entry or issue time rather than the clinical time.

### `INTERVAL_CROSSING`: Interval events crossing the prediction time

Events with a start and end time (infusions, ventilation, medication orders) start before the prediction time but their totals include volume or duration after it.

*Example:* Total vasopressor amount for an infusion still running at the prediction time.

*Remedy:* Truncate interval events at the prediction time or prorate their amounts.

### `UNDATED_SOURCE`: Undated or day-resolution sources

Features come from sources without a usable time stamp, which are typically finalised at discharge, or from sources known only at day resolution.

*Example:* Billing diagnosis codes of the current admission used in an admission-time model.

*Remedy:* Use diagnoses whose entry time is at or before the prediction time (time-stamped problem lists) or codes from earlier encounters; never use undated billing codes of the current encounter.

## Feature content and hindsight

Some fields describe the whole stay or its end (length of stay, discharge disposition, billing codes assigned after discharge) or record decisions taken close to the outcome (comfort care, code status). They give the model hindsight even when their time stamp looks harmless.

### `HINDSIGHT_VARIABLE`: Hindsight variable

A feature is only known at or after discharge, or summarises the whole stay, such as length of stay, discharge location or discharge weight.

*Example:* Length of ICU stay used as a predictor of in-hospital mortality.

*Remedy:* Remove the variable or replace it with a version truncated at the prediction time.

### `OUTCOME_ENCODING`: Outcome encoded in a feature

A feature directly records the observed outcome or a deterministic function of it. A predicted risk score is not an outcome; it is a first-day summary with its own availability time.

*Example:* An observed 'died in hospital' flag stored in the same severity table as the predictors.

*Remedy:* Remove every column that records or is derived from the observed outcome.

### `OUTCOME_PROXY`: Outcome proxy

A feature records a decision or event that is closely tied to the outcome and usually happens close to it, such as comfort-care orders, palliative care, do-not-resuscitate status or brain death. Documentation patterns can themselves reflect prognosis, so a proxy documented before the prediction time is a workflow signal that needs a decision about intended use, not automatic removal.

*Example:* A palliative care encounter code used to predict death in the same admission.

*Remedy:* Exclude proxies, or restrict them to documentation before the prediction time, state that choice and show performance without them.

### `FIRST_DAY_SUMMARY`: First-day summary used before the first day ends

Severity scores, predicted risks and worst values summarising the first 24 hours are used by a model that predicts earlier than the end of that window.

*Example:* APACHE worst-of-day-one variables in a model scored at ICU admission plus 6 hours.

*Remedy:* Recompute the summary over the window that ends at the prediction time.

### `SINGLE_FEATURE_DOMINANCE`: Implausibly strong single feature

One feature on its own separates outcomes almost perfectly, which in clinical prediction is far more often a leak than a discovery.

*Example:* A treatment code that is only ever recorded for patients who died.

*Remedy:* Trace the feature to its source table and time stamp before trusting it.

### `MISSINGNESS_PROXY`: Missingness pattern encodes the outcome

Whether a value is missing predicts the outcome strongly, often because the value is only recorded after the outcome or only for patients who survive long enough.

*Example:* A discharge measurement that is missing for every patient who died.

*Remedy:* Check when the variable is recorded relative to the outcome and the prediction time.

## Cohort and label definition

Who is eligible and what counts as the outcome must be decided from information available at the prediction time. Keeping patients who already had the outcome, selecting on future stay length, or counting incomplete follow-up as a negative label distorts the task itself.

### `POST_OUTCOME_INSTANCE`: Outcome already present at prediction time

Positive instances where the outcome occurred at or before the prediction time, so the model detects rather than predicts it.

*Example:* Patients already in acute kidney injury at the prediction time kept as positives.

*Remedy:* Exclude instances whose outcome precedes the prediction time, or add a prediction gap.

### `COHORT_FUTURE_INFORMATION`: Eligibility decided with future information

Inclusion or exclusion criteria use clinical information that only becomes available after the prediction time, which selects patients by their future.

*Example:* Requiring an ICU stay of at least 48 hours for a model scored at 24 hours.

*Remedy:* Define eligibility only from information available at the prediction time.

### `COHORT_OUTCOME_COMPLETENESS`: Cohort restricted to instances with a recorded outcome

Instances are excluded because their outcome was not recorded later (for example a missing discharge status). The criterion is not known at the prediction time; it changes the evaluated population and must be reported separately from landmark eligibility.

*Example:* Excluding stays without a hospital discharge status from a mortality cohort.

*Remedy:* Keep the landmark population, report how many instances lack an outcome and handle them as censored or by sensitivity analysis rather than as an eligibility rule.

### `LABEL_ASCERTAINMENT`: Negative labels from incomplete ascertainment

Instances are labelled negative although follow-up ended before the outcome window closed or no measurement able to detect the outcome was taken. Their label is unknown, not negative.

*Example:* Counting patients with no creatinine measured after the prediction time as free of AKI.

*Remedy:* Separate observed negatives from unascertained instances, report both counts and analyse the observed-outcome endpoint or treat incomplete follow-up as censored.

## Pipeline and evaluation

Every learned step (imputation, scaling, feature selection, resampling, tuning, threshold choice) must be fitted without the evaluation data. Using the test split for any of them makes its estimate optimistic, most of all in small samples.

### `PREPROCESSING_FIT`: Preprocessing or feature selection fitted on evaluation data

Scalers, imputers, encoders or feature selectors learned their parameters from data that includes the evaluation split.

*Example:* StandardScaler fitted on the full dataset before train_test_split.

*Remedy:* Fit every learned transformation on the training split only, ideally inside a Pipeline.

### `SYNTHETIC_IN_EVALUATION`: Synthetic or resampled records in evaluation data

Oversampling such as SMOTE was applied before splitting, so the evaluation data contains interpolated records built from training patients.

*Example:* SMOTE on the full cohort followed by a random 70/30 split.

*Remedy:* Resample only inside the training split or inside each cross-validation fold.

### `EVALUATION_REUSE`: Decisions tuned on evaluation data

Thresholds, hyperparameters or model choices were selected using the evaluation split, which then no longer gives an unbiased estimate.

*Example:* Choosing the alert threshold that maximises Youden's J on the test set.

*Remedy:* Tune on a validation split or inside cross-validation and touch the test split once.

# Checks

| check_id | family | covers | basis | inputs | description |
|---|---|---|---|---|---|
| entity_overlap | Split integrity | ENTITY_OVERLAP | data | split; patient_id, encounter_id or stay_id | Compares the patient, encounter and stay identifiers of every pair of splits and reports any identifier that appears in more than one, with the share of evaluation rows affected. |
| site_overlap | Split integrity | SITE_OVERLAP | data | split; site_id; split_strategy | Compares site identifiers between training and each evaluation split. Shared sites fail the check only when the split is described as site-held-out or external; otherwise they are reported as internal validation. |
| duplicate_records | Split integrity | DUPLICATE_RECORD | data | split with a training part; at least two feature columns | Hashes every feature vector (numbers rounded to a fixed precision) and reports evaluation rows whose vector also occurs in training, with how often their labels agree. |
| temporal_order | Split integrity | SPLIT_ORDER | data | split with a training part; calendar_time or index_time; split_strategy | For a split described as temporal, checks that training precedes every evaluation split on the calendar variable, and that the variable is valid across patients: in databases whose dates are shifted per patient, only the released calendar periods can order patients in time. |
| event_timing | Timing and event sequence | FUTURE_EVENT, AVAILABILITY_LAG, INTERVAL_CROSSING, UNDATED_SOURCE | provenance | events (provenance of the features); index_time; an entity identifier | Uses an event-level provenance log (the rows each feature was computed from) to find events recorded after the prediction time, results not yet available, intervals running past the prediction time and undated sources. Events whose availability was assumed rather than recorded are counted, and the availability result is marked as partially verified when there are any. |
| truncation_invariance | Timing and event sequence | FUTURE_EVENT | provenance | feature_builder; raw_events; index_time; an entity identifier | Rebuilds features with the user's own feature function from events truncated at the prediction time and compares them with features built from the full record. Any difference means the feature function reads information from after the prediction time. |
| hindsight_features | Feature content and hindsight | HINDSIGHT_VARIABLE, OUTCOME_ENCODING, UNDATED_SOURCE, FIRST_DAY_SUMMARY | data | feature columns; dataset registry or feature_sources (optional) | Traces each feature to its source table and column (from feature_sources, or from the dataset registry by name) and flags observed-outcome fields, discharge-time fields, undated billing sources, day-resolution sources and first-day summaries used before the first day is over. Features from time-stamped sources (such as diagnoses with an entry time) are not flagged here; their timing is verified by event_timing from provenance. |
| outcome_proxies | Feature content and hindsight | OUTCOME_PROXY | data | feature columns | Flags features that represent treatment-limitation, palliative, end-of-life or death-related documentation, from feature names, source tables and categorical values. A proxy restricted to documentation before the prediction time is still reported for review, because whether it belongs in the model depends on the intended use. |
| single_feature_dominance | Feature content and hindsight | SINGLE_FEATURE_DOMINANCE, OUTCOME_ENCODING | data | binary label; feature columns | Computes the univariate AUROC of every feature on the training rows and flags features that are copies of the label or separate outcomes almost perfectly. |
| missingness_proxy | Feature content and hindsight | MISSINGNESS_PROXY | data | binary label; feature columns | Computes the AUROC of each feature's missingness indicator for the outcome on the training rows. |
| outcome_timing | Cohort and label definition | POST_OUTCOME_INSTANCE | provenance | outcome_time; index_time | Compares each positive instance's outcome time with its prediction time. |
| eligibility_timing | Cohort and label definition | COHORT_FUTURE_INFORMATION | provenance | eligibility_time; index_time | Compares the time each row qualified for the cohort with its prediction time. |
| cohort_selection | Cohort and label definition | COHORT_FUTURE_INFORMATION, COHORT_OUTCOME_COMPLETENESS | provenance | cohort_flow (a CohortFlow) | Reads a CohortFlow and reports steps that use information from after the prediction time (leakage) and steps that restrict the cohort to instances whose outcome was recorded later (a change of the evaluated population that must be reported separately from landmark eligibility). |
| label_ascertainment | Cohort and label definition | LABEL_ASCERTAINMENT | provenance | binary label; ascertainment status column, or followup_end with outcome_horizon and index_time | Counts instances labelled negative whose outcome was not ascertained: follow-up ended before the outcome window closed, nothing able to detect the outcome was measured, or a competing death came first. Uses either an ascertainment status column (as produced by icu_leakage_check.outcomes) or the end of follow-up and the outcome horizon. |
| preprocessing_fit | Pipeline and evaluation | PREPROCESSING_FIT | provenance | preprocessor (a fitted scikit-learn transformer or Pipeline); split with a training part | Recomputes the statistics stored in fitted scalers, imputers, variance filters and univariate feature selectors on the training rows and on all rows, and reports which one the fitted object matches. |
| feature_selection | Pipeline and evaluation | PREPROCESSING_FIT | provenance | feature_selection {'selected': [...], 'statistic': 'auroc', 'candidates': [...]}; binary label; split | Replays a univariate feature selection (the top k features by a statistic) on the training rows and on all rows, and reports which one reproduces the features the model uses. |
| synthetic_samples | Pipeline and evaluation | SYNTHETIC_IN_EVALUATION | data | binary label; split; numeric feature columns | Interpolating oversamplers such as SMOTE create minority-class rows with fractional values in columns that are otherwise whole numbers (flags, counts, scores), or rows lying exactly between two minority neighbours. Finding such rows in an evaluation split shows the oversampling happened before the split. |
| model_selection | Pipeline and evaluation | EVALUATION_REUSE | provenance | tuning_log with columns valid_score, test_score, selected | Reads a tuning log (one row per candidate configuration with its validation and test scores and a flag for the chosen one) and reports whether the chosen configuration is the best on the test split rather than on validation. |
| threshold_selection | Pipeline and evaluation | EVALUATION_REUSE | provenance | scores; threshold; binary label; test and validation or training splits | Computes the Youden- and F1-optimal thresholds on the test split and on the validation (or training) split and reports a reported threshold that equals a test-set optimum but not the reference one. |
| declarations | Pipeline and evaluation | COHORT_FUTURE_INFORMATION, DATASET_OVERLAP, EVALUATION_REUSE, FUTURE_EVENT, LABEL_ASCERTAINMENT, POST_OUTCOME_INSTANCE, PREPROCESSING_FIT, SYNTHETIC_IN_EVALUATION | declaration | declarations {item: True/False} | Records practices that cannot be verified from the inputs supplied, as declared by the analyst. Declarations are reported separately from findings verified from data or provenance. |
