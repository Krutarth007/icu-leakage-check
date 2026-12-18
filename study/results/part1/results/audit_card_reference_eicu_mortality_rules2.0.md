# Audit card: eICU-CRD reference pipeline, in-hospital mortality, logistic regression (rule set 2.0)

- **Verdict:** Review needed
- **Evidence tier:** provenance + declarations (mode: full)
- **Data:** 129258 rows, 93 features, label 'label', split strategy patient, dataset eicu
- **Software:** icu-leakage-check 2.1.0, rule set 2.0 sha256:0870835e2dc9
- **Checks: 19 of 20 ran (0 fail, 1 warn, 18 pass); 1 not run; 0 error**

## Checks

| Check | Covers | Basis | Status |
|---|---|---|---|
| entity_overlap | ENTITY_OVERLAP | data | pass |
| site_overlap | SITE_OVERLAP | data | pass |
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
| cohort_selection | COHORT_FUTURE_INFORMATION, COHORT_OUTCOME_COMPLETENESS | provenance | warn |
| label_ascertainment | LABEL_ASCERTAINMENT | provenance | pass |
| preprocessing_fit | PREPROCESSING_FIT | provenance | pass |
| feature_selection | PREPROCESSING_FIT | provenance | not run |
| synthetic_samples | SYNTHETIC_IN_EVALUATION | data | pass |
| model_selection | EVALUATION_REUSE | provenance | pass |
| threshold_selection | EVALUATION_REUSE | provenance | pass |
| declarations | COHORT_FUTURE_INFORMATION, DATASET_OVERLAP, EVALUATION_REUSE, FUTURE_EVENT, LABEL_ASCERTAINMENT, POST_OUTCOME_INSTANCE, PREPROCESSING_FIT, SYNTHETIC_IN_EVALUATION | declaration | pass |

## Leakage types

| Family | Leakage type | Verification | Status |
|---|---|---|---|
| Split integrity | DATASET_OVERLAP | declared | pass |
| Split integrity | DUPLICATE_RECORD | verified | pass |
| Split integrity | ENTITY_OVERLAP | verified | pass |
| Split integrity | SITE_OVERLAP | verified | pass |
| Split integrity | SPLIT_ORDER | verified | pass |
| Timing and event sequence | AVAILABILITY_LAG | partial | pass |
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
| Cohort and label definition | COHORT_OUTCOME_COMPLETENESS | verified | warn |
| Cohort and label definition | LABEL_ASCERTAINMENT | verified | pass |
| Cohort and label definition | POST_OUTCOME_INSTANCE | verified | pass |
| Pipeline and evaluation | EVALUATION_REUSE | verified | pass |
| Pipeline and evaluation | PREPROCESSING_FIT | verified | pass |
| Pipeline and evaluation | SYNTHETIC_IN_EVALUATION | verified | pass |

## Findings to resolve

- **WARN medium** cohort_selection (COHORT_OUTCOME_COMPLETENESS, provenance): 1 cohort step(s) keep only records whose outcome was recorded later, excluding 1,190: Hospital discharge status recorded (1,190; applies to mortality). This is not landmark eligibility; report it separately.

## Not verified

- feature_selection: feature_selection with 'selected'

_An audit card records what was checked and what could not be verified with the inputs supplied. Checks that did not run verified nothing. A card is not a certificate of clinical safety or of regulatory compliance._
