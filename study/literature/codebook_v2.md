# Codebook version 2: indicator definitions

Each indicator is coded from what the article reports (Methods, Results and tables), not from what the authors probably did.
Categories: `risk`, `safe`, `unclear`, `not_mentioned`, `na`. For the reporting-safeguard indicators I03, I04 and I10,
`risk` means that the safeguard is not reported; `not_mentioned` is not used for them.

## I01. Split allows the same patient in training and test

*Purpose.* Patients with several ICU stays must not contribute stays to both training and test sets.

*Applies to.* All studies.

* `risk`: Stays, admissions or rows are split at random, or cross-validation is used, without grouping by patient and without keeping one stay per patient.
* `safe`: The split or cross-validation is by patient, or only one stay per patient (for example the first) is kept.
* `unclear`: A split or cross-validation is described but its unit (patient or stay) cannot be determined.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I02. Features summarised over the whole stay

*Purpose.* Predictors must be computed only from data recorded up to the prediction time.

*Applies to.* All studies.

* `risk`: Predictors are summarised over the whole ICU or hospital stay (for example the worst value during the ICU stay).
* `safe`: A window ending at the prediction time is stated (for example the first 24 hours, or values at admission).
* `unclear`: Predictors are described but the window over which they were taken is not stated.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I03. Result availability time not handled

*Purpose.* Reporting safeguard: a laboratory value charted before the prediction time may have been resulted hours later; predictors should use results available by the prediction time.

*Applies to.* All studies.

* `risk`: No statement that results were restricted to those available (resulted, stored or verified) by the prediction time.
* `safe`: Such a restriction is stated (for example use of the result or store time).
* `unclear`: Not used for this indicator.
* `not_mentioned`: not used for this indicator.
* `na`: the indicator does not apply (see *Applies to*).

## I04. Running infusions or ventilation not truncated at the prediction time

*Purpose.* Reporting safeguard: infusions, ventilation and other interval records still running at the prediction time should be truncated or prorated there, not counted in full.

*Applies to.* MIMIC-IV studies whose predictors include infusions, vasopressors, ventilation or urine output; otherwise na.

* `risk`: No statement that interval records were truncated or prorated at the prediction time.
* `safe`: Truncation or proration at the prediction time is stated.
* `unclear`: Not used for this indicator.
* `not_mentioned`: not used for this indicator.
* `na`: the indicator does not apply (see *Applies to*).

## I05. Length of stay or discharge information used as a predictor

*Purpose.* Length of stay and discharge information are known only at the end of the stay.

*Applies to.* All studies except those whose outcome is length of stay (na).

* `risk`: Length of stay, discharge location, disposition or status is among the predictors.
* `safe`: Such variables are explicitly excluded from the predictors.
* `unclear`: A variable that may be length of stay or discharge information is listed but cannot be identified.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I06. Observed-outcome or discharge-status field used as a predictor (eICU-CRD)

*Purpose.* An observed-outcome column must not be a predictor. In eICU-CRD, apachePatientResult holds both the observed outcome (actualhospitalmortality) and APACHE predicted mortality; only the observed outcome and discharge status, location or time belong here. APACHE predicted mortality is coded under I09.

*Applies to.* eICU-CRD studies; otherwise na.

* `risk`: Observed hospital or ICU mortality, or hospital or unit discharge status, location or time, is among the predictors.
* `safe`: Such fields are explicitly excluded from the predictors.
* `unclear`: Variables from apachePatientResult or the patient table are used, and it cannot be determined whether observed-outcome or discharge fields were among them.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I07. Diagnosis codes not available at the prediction time

*Purpose.* Diagnoses used as predictors must be available at the prediction time. Billing codes of the index admission are assigned after discharge; eICU-CRD diagnoses carry an entry time (diagnosisoffset).

*Applies to.* All studies.

* `risk`: Comorbidities or diagnoses are taken from discharge or billing codes of the admission being predicted (MIMIC-IV diagnoses_icd of the same hadm_id), or from eICU-CRD diagnosis entries without restriction to those entered before the prediction time.
* `safe`: Diagnoses come from earlier admissions only, from time-stamped entries made before the prediction time, from the admission diagnosis, or from past history recorded at admission.
* `unclear`: A comorbidity index (Charlson, Elixhauser) or ICD-based comorbidities are used without their source admission or timing.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I08. Code status or care limitation used as a predictor

*Purpose.* Code status and care-limitation documentation can follow the clinical decision that precedes death.

*Applies to.* All studies.

* `risk`: Do-not-resuscitate orders, code status, comfort or palliative care, hospice or limitation of treatment are predictors with documentation after the prediction time allowed (for example any time during the stay).
* `safe`: Such predictors are restricted to documentation before the prediction time, or explicitly excluded.
* `unclear`: Such predictors are used and the documentation time is not stated.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I09. First-day severity scores or APACHE predicted mortality in an earlier prediction

*Purpose.* First-day severity scores and APACHE predicted mortality summarise the first 24 hours; a model that predicts earlier cannot use them.

*Applies to.* Models whose prediction time is earlier than 24 hours after ICU admission (at admission, within 6 hours, hourly or continuous); otherwise na.

* `risk`: APACHE, SAPS, SOFA, OASIS or similar scores over the first 24 hours, or APACHE predicted mortality, are predictors.
* `safe`: Scores are restricted to data available by the prediction time.
* `unclear`: Scores are predictors and their window is not stated.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I10. Patients with the outcome at the prediction time not excluded

*Purpose.* Reporting safeguard: patients who already have the outcome at the prediction time should be excluded.

*Applies to.* Studies predicting an event that can be present at the prediction time (AKI, sepsis, delirium, respiratory failure, shock, bleeding or thrombosis); na for mortality and length of stay.

* `risk`: No statement that patients with the outcome at or before the prediction time were excluded.
* `safe`: Such an exclusion is stated.
* `unclear`: Not used for this indicator.
* `not_mentioned`: not used for this indicator.
* `na`: the indicator does not apply (see *Applies to*).

## I11. Imputation or scaling fitted on all data

*Purpose.* Imputation, scaling and other preprocessing must be fitted on the training data only.

*Applies to.* All studies.

* `risk`: Preprocessing is described on the whole dataset or before the split.
* `safe`: Preprocessing is fitted on the training data (or within training folds) only.
* `unclear`: Preprocessing is described without saying on which data it was fitted.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I12. Feature selection on all data

*Purpose.* Feature selection must use the training data only.

*Applies to.* All studies.

* `risk`: LASSO, univariate screening or other selection is described on the whole dataset or before the split.
* `safe`: Selection is performed on the training data (or within training folds) only.
* `unclear`: Selection is described without saying on which data.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I13. Resampling before the split

*Purpose.* Oversampling or undersampling must be confined to the training data; synthetic rows must not reach evaluation data.

*Applies to.* All studies.

* `risk`: Resampling (for example SMOTE) is applied to the whole dataset or before the split.
* `safe`: Resampling is applied to the training data (or within training folds) only.
* `unclear`: Resampling is described without saying on which data.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I14. Threshold chosen on the test set

*Purpose.* The decision threshold must be chosen without the data used to report threshold-based performance.

*Applies to.* All studies.

* `risk`: A cut-off (for example Youden's) is determined in the same test or validation data in which sensitivity, specificity or similar metrics are reported.
* `safe`: The threshold is fixed in training or development data.
* `unclear`: Threshold-based metrics are reported but the threshold's source is not stated.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I15. Hyperparameters or final model chosen on the test set

*Purpose.* Hyperparameters and the final model must be chosen without the test data.

*Applies to.* All studies.

* `risk`: Tuning is done on the test set, or the final model is the one with the best test performance among those compared.
* `safe`: Tuning and model choice use cross-validation within training data or a separate validation set.
* `unclear`: Tuning or model choice is described without saying on which data.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I16. Temporal validation on shifted MIMIC-IV dates

*Purpose.* MIMIC-IV dates are shifted per patient; only anchor_year_group gives true calendar time.

*Applies to.* MIMIC-IV studies; otherwise na.

* `risk`: A temporal validation is ordered by shifted admission dates or years without anchor_year_group.
* `safe`: A temporal validation uses anchor_year_group.
* `unclear`: A temporal validation is described but its time basis cannot be determined.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).

## I17. Overlapping data presented as external validation

*Purpose.* External validation must use data that share no patients or hospitals with the development data (MIMIC-III and MIMIC-IV overlap in 2008 to 2012).

*Applies to.* All studies.

* `risk`: Validation called external uses MIMIC-III for a MIMIC-IV model, or a split of the same database.
* `safe`: External validation uses another source without overlap (for example eICU-CRD for a MIMIC-IV model, another hospital or database) or eICU-CRD hospitals held out from development.
* `unclear`: Validation is called external and the overlap cannot be judged.
* `not_mentioned`: the step is not described.
* `na`: the indicator does not apply (see *Applies to*).
