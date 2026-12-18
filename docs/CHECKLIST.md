# ICU-LEAK checklist

One yes-or-no question per leakage mechanism, for authors, peer reviewers, procurement and governance
teams. Answer each question for the model under review and attach the evidence. The checklist can be
used without the software, for example for a proprietary model; when an audit result is available,
`icu_leakage_check.checklist.checklist(result)` fills in what the audit verified for each item.
Items are listed in catalogue order and are not ranked: how much each practice matters depends on the
outcome, the data and the sample size.

| Item | Question | Verified by | Least evidence | Answer |
|---|---|---|---|---|
| E01 | Were training and test sets split by patient, so that no patient contributes records to both? | entity_overlap, duplicate_records | data |  |
| E02 | Is every feature computed only from data recorded up to the prediction time? | event_timing, truncation_invariance | provenance |  |
| E03 | Is every feature restricted to results available (stored, verified or issued) by the prediction time, not only charted before it? | event_timing | provenance |  |
| E04 | Are infusions, ventilation and other interval records still running at the prediction time truncated or prorated? | event_timing | provenance |  |
| E05 | Are length of stay, discharge information and other end-of-stay fields excluded from the predictors? | hindsight_features, single_feature_dominance | data |  |
| E06 | Are observed-outcome fields (for example recorded hospital mortality in a severity table) excluded from the predictors? Predicted risk scores are first-day summaries, covered by E09. | hindsight_features, single_feature_dominance | data |  |
| E07 | Are current-admission diagnoses used only when time-stamped at or before the prediction time, and are undated billing codes taken only from earlier admissions? | hindsight_features, event_timing | data |  |
| E08 | Are code status, care limitation and end-of-life documentation restricted to entries made before the prediction time, and is their use justified by the intended use? | outcome_proxies, event_timing | data |  |
| E09 | Are severity scores and predicted risks used only when their measurement window ends by the prediction time? | hindsight_features, eligibility_timing, cohort_selection | provenance |  |
| E10 | Were instances that already had the outcome at the prediction time excluded? | outcome_timing | provenance |  |
| E11 | Were imputation, scaling and other preprocessing fitted on the training set only? | preprocessing_fit | provenance |  |
| E12 | Was feature selection performed on the training set only? | feature_selection, preprocessing_fit, declarations | provenance |  |
| E13 | Was resampling (for example SMOTE) applied inside the training set only, with the test set untouched? | synthetic_samples, duplicate_records | data |  |
| E14 | Was the decision threshold chosen without the test set? | threshold_selection, declarations | provenance |  |
| E15 | Were hyperparameters and the final model chosen without the test set? | model_selection, declarations | provenance |  |
| E16 | If validation is called temporal, is it ordered by a calendar variable valid across patients (in MIMIC-IV, anchor_year_group), not by dates shifted per patient? | temporal_order | data |  |
| E17 | If validation is called external, does the external set share no hospitals, patients or collection period with the development data (MIMIC-III and MIMIC-IV overlap in 2008 to 2012)? | site_overlap, entity_overlap, declarations | data |  |
| S01 | Are exclusions for a missing outcome reported separately from eligibility at the prediction time, and applied only to the analyses of that outcome? | cohort_selection | provenance |  |
| S02 | Are instances whose outcome window was not observed (no follow-up, no measurement) kept apart from observed negatives? | label_ascertainment | provenance |  |


*Least evidence* is the least input with which the audit can verify the item: *data* (the prediction
table), *provenance* (inputs that document how the table was built) or *declaration* (the analyst's
statement, recorded but not verified).
