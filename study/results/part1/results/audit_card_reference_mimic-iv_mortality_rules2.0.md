# Audit card: MIMIC-IV reference pipeline, in-hospital mortality, logistic regression (rule set 2.0)

- **Verdict:** Leakage detected
- **Evidence tier:** provenance + declarations (mode: full)
- **Data:** 57460 rows, 110 features, label 'label', split strategy patient, dataset mimic-iv
- **Software:** icu-leakage-check 2.1.0, rule set 2.0 sha256:0870835e2dc9
- **Checks: 18 of 20 ran (1 fail, 0 warn, 17 pass); 2 not run; 0 error**

## Checks

| Check | Covers | Basis | Status |
|---|---|---|---|
| entity_overlap | ENTITY_OVERLAP | data | pass |
| site_overlap | SITE_OVERLAP | data | not run |
| duplicate_records | DUPLICATE_RECORD | data | pass |
| temporal_order | SPLIT_ORDER | data | pass |
| event_timing | FUTURE_EVENT, AVAILABILITY_LAG, INTERVAL_CROSSING, UNDATED_SOURCE | provenance | pass |
| truncation_invariance | FUTURE_EVENT | provenance | pass |
| hindsight_features | HINDSIGHT_VARIABLE, OUTCOME_ENCODING, UNDATED_SOURCE, FIRST_DAY_SUMMARY | data | pass |
| outcome_proxies | OUTCOME_PROXY | data | pass |
| single_feature_dominance | SINGLE_FEATURE_DOMINANCE, OUTCOME_ENCODING | data | pass |
| missingness_proxy | MISSINGNESS_PROXY | data | pass |
| outcome_timing | POST_OUTCOME_INSTANCE | provenance | pass |
| eligibility_timing | COHORT_FUTURE_INFORMATION | provenance | pass |
| cohort_selection | COHORT_FUTURE_INFORMATION, COHORT_OUTCOME_COMPLETENESS | provenance | pass |
| label_ascertainment | LABEL_ASCERTAINMENT | provenance | pass |
| preprocessing_fit | PREPROCESSING_FIT | provenance | pass |
| feature_selection | PREPROCESSING_FIT | provenance | not run |
| synthetic_samples | SYNTHETIC_IN_EVALUATION | data | fail |
| model_selection | EVALUATION_REUSE | provenance | pass |
| threshold_selection | EVALUATION_REUSE | provenance | pass |
| declarations | COHORT_FUTURE_INFORMATION, DATASET_OVERLAP, EVALUATION_REUSE, FUTURE_EVENT, LABEL_ASCERTAINMENT, POST_OUTCOME_INSTANCE, PREPROCESSING_FIT, SYNTHETIC_IN_EVALUATION | declaration | pass |

## Leakage types

| Family | Leakage type | Verification | Status |
|---|---|---|---|
| Split integrity | DATASET_OVERLAP | declared | pass |
| Split integrity | DUPLICATE_RECORD | verified | pass |
| Split integrity | ENTITY_OVERLAP | verified | pass |
| Split integrity | SITE_OVERLAP | not verified | skipped |
| Split integrity | SPLIT_ORDER | verified | pass |
| Timing and event sequence | AVAILABILITY_LAG | verified | pass |
| Timing and event sequence | FUTURE_EVENT | verified | pass |
| Timing and event sequence | INTERVAL_CROSSING | verified | pass |
| Timing and event sequence | UNDATED_SOURCE | verified | pass |
| Feature content and hindsight | FIRST_DAY_SUMMARY | verified | pass |
| Feature content and hindsight | HINDSIGHT_VARIABLE | verified | pass |
| Feature content and hindsight | MISSINGNESS_PROXY | verified | pass |
| Feature content and hindsight | OUTCOME_ENCODING | verified | pass |
| Feature content and hindsight | OUTCOME_PROXY | verified | pass |
| Feature content and hindsight | SINGLE_FEATURE_DOMINANCE | verified | pass |
| Cohort and label definition | COHORT_FUTURE_INFORMATION | verified | pass |
| Cohort and label definition | COHORT_OUTCOME_COMPLETENESS | verified | pass |
| Cohort and label definition | LABEL_ASCERTAINMENT | verified | pass |
| Cohort and label definition | POST_OUTCOME_INSTANCE | verified | pass |
| Pipeline and evaluation | EVALUATION_REUSE | verified | pass |
| Pipeline and evaluation | PREPROCESSING_FIT | verified | pass |
| Pipeline and evaluation | SYNTHETIC_IN_EVALUATION | verified | fail |

## Findings to resolve

- **FAIL critical** synthetic_samples (SYNTHETIC_IN_EVALUATION, data): Evaluation split(s) valid, test contain rows of class 1 that are interpolations of other rows of that class (fractional values in integer columns or exact collinearity with two neighbours), the signature of synthetic oversampling before the split.

## Not verified

- site_overlap: site_id
- feature_selection: feature_selection with 'selected'

_An audit card records what was checked and what could not be verified with the inputs supplied. Checks that did not run verified nothing. A card is not a certificate of clinical safety or of regulatory compliance._
