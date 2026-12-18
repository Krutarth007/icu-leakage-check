# The study: data leakage in ICU prediction models on MIMIC-IV and eICU-CRD

This folder holds the analysis notebooks, aggregate results and literature material of the study that
introduced [`icu-leakage-check`](https://pypi.org/project/icu-leakage-check/) (version 2.1.0, the package at
the root of this repository). It is GitHub release **R1**.

**Explore the results interactively:** <https://krutarth007.github.io/icu-leakage-check/>

## What the study did

1. **Controlled experiments.** Seventeen leakage mechanisms, each a practice described in published ICU
   prediction studies, were added one at a time to a leakage-safe reference pipeline in each database. The
   model predicts, 24 h after ICU admission, in-hospital mortality, prolonged ICU stay (more than 4 days)
   or acute kidney injury (AKI) between 24 and 72 h, with logistic regression and gradient boosting. Every
   other step was held fixed, and leaky and clean models were compared on the same test patients wherever
   the mechanism changes only the predictors, with a patient-level bootstrap.
2. **Audit detection.** Every leaky pipeline and every negative control was audited with
   `icu-leakage-check` at four levels of evidence (feature names hidden, the prediction table, with
   provenance, and with declarations) under the frozen rule set 2.0 and the corrected rule set 2.1.
3. **Study size, operational consequences and an exploratory literature screen.** Procedural mechanisms
   were repeated in simulated studies of 500 to 10,000 stays; combined leaks were tested for additivity; an
   alerting example translates inflation into alerts and missed outcomes; and 793 full-text MIMIC-IV and
   eICU-CRD prediction studies were coded by fixed rules into automated reporting categories, which describe
   what the texts report, not verified leakage in their authors' pipelines.

## Main findings

| | |
|---|---|
| Cohorts | 57,460 MIMIC-IV stays (42,067 patients) and 130,448 eICU-CRD stays (103,009 patients) |
| Largest AUROC inflation, full cohorts | Discharge fields and length of stay up to +0.274; oversampling before the split with synthetic test rows up to +0.237; look-ahead features up to +0.195 for AKI with complete ascertainment (+0.170 for detected AKI); observed-outcome column (eICU-CRD) up to +0.156; care-limitation documentation at any time up to +0.081 |
| Small studies | Oversampling before the split, in-hospital mortality: +0.150 to +0.183 at 500 stays on real test rows (+0.167 to +0.218 with synthetic test rows), against +0.015 to +0.098 at 10,000 stays; for AKI up to +0.370 and +0.413 at 500 stays |
| Combined leaks | Sub-additive: combined inflation was 0.87 (SE 0.004) times the sum of the single inflations |
| Audit detection | All 17 tested cases in each database (34) detected with provenance and pipeline objects, none through declarations alone, identically under both rule sets; from the prediction table, 6 of 17 (MIMIC-IV) and 8 of 17 (eICU-CRD); with feature names hidden, 5 of 17 in each |
| Negative controls | Under rule set 2.1 the tested clean pipelines and comparators raised no leakage finding. Rule set 2.1 corrects one test after rule set 2.0 raised a false oversampling finding on the clean MIMIC-IV reference audits, so this is not an independent estimate of specificity |
| Operational example | With discharge fields leaked (MIMIC-IV mortality, logistic regression), a team planning 80% sensitivity would budget 91 alerts per 1,000 eligible stays instead of 293 and reach 45.5% sensitivity |
| Literature screen | The automated screen classified 2 of 793 studies as reporting predictors restricted to results available at the prediction time, and a split allowing the same patient in training and test as described in 27.4%; reported AUROC showed no clear difference by described practice (unadjusted difference in medians 0.0055, 95% CI -0.019 to 0.027) |

The numbers come from `results/part*/results/key_numbers_part*.json` and the tables listed below.

## Leakage mechanisms

| ID | Mechanism | Family |
|---|---|---|
| E01 | Repeat stays of test patients in training (E01b: row-level random split, as reported) | Split integrity |
| E02 | Look-ahead: features beyond the prediction time (E02c: combined with E03 and E04) | Timing and event sequence |
| E03 | Clinical-time filter ignoring when results became available | Timing and event sequence |
| E04 | Full totals of infusions and ventilation still running at the prediction time (MIMIC-IV) | Timing and event sequence |
| E05 | Discharge fields and length of stay as predictors | Feature content and hindsight |
| E06 | Observed-outcome column next to the predictors (eICU-CRD) | Feature content and hindsight |
| E07 | Diagnoses not available at the prediction time | Feature content and hindsight |
| E08 | Care limitation and code status documented at any time | Feature content and hindsight |
| E09 | First-day severity summaries in a 6-h model (eICU-CRD) | Feature content and hindsight |
| E10 | Stays already in AKI at 24 h kept in the cohort (E10b: evaluated as reported) | Cohort and label definition |
| E11 | Preprocessing fitted on all rows | Pipeline and evaluation |
| E12 | Feature selection on all rows | Pipeline and evaluation |
| E13 | Oversampling before the split (E13b: synthetic rows kept in the test set, as reported) | Pipeline and evaluation |
| E14 | Decision threshold chosen on the test set | Pipeline and evaluation |
| E15 | Hyperparameters chosen on the test set | Pipeline and evaluation |
| E16 | "Temporal" validation ordered by MIMIC-IV shifted dates | Split integrity |
| E17 | Overlapping data presented as external validation | Split integrity |

Comparators restrict the same predictors to information available at 24 h: E07n (diagnoses), E08b (care
limitation documented before 24 h) and E06p (APACHE predicted mortality at 24 h, borderline because its
computation time is not recorded).

## Folder structure

```
study/
├── README.md
├── verify_results.py        checks every result file against its manifest
├── notebooks/
│   ├── Part1_R1_cohorts_clocks_reference.ipynb
│   ├── Part2_R1_leakage_experiments_detection.ipynb
│   └── Part3_R1_literature_audit_and_impact.ipynb
├── results/
│   ├── part1/   cohorts, outcome ascertainment, the two event clocks, reference pipelines and their audit
│   ├── part2/   inflation and detection for every mechanism, negative controls, sensitivity analyses
│   └── part3/   literature screen, study size, additivity, operational example, ICU-LEAK checklist
└── literature/  search query, screening decisions, codebooks and coding sheets
```

Each `results/partN/` folder holds `manifest_partN.json` (software versions, configuration, the SHA-256 of
every file the notebook wrote, including patient-level files that are not shared, and a hash chain linking
the three parts) and `results/` with `tables/` (CSV), `figures/` (PDF and PNG), `key_numbers_partN.json`
and, for Part 1, the audit cards of the reference pipelines. All tables are aggregates, and counts from 1
to 9 are suppressed.

Check the files against the manifests:

```bash
python study/verify_results.py
```

## Where to find each result

| Topic | File (under `results/`) |
|---|---|
| Cohort flow for each outcome | `part1/results/tables/s6_cohort_flow_by_outcome.csv` |
| Cohort characteristics | `part1/results/tables/s13_table1.csv` |
| AKI outcome ascertainment | `part1/results/tables/s6_outcome_ascertainment.csv` |
| Clinical and availability clock of every source | `part1/results/tables/s8_study_clock_table.csv` |
| Availability delays and values arriving after the prediction time | `part1/results/tables/s12_availability_lag_by_variable.csv`, `s12_availability_at_prediction_time.csv`, `s12_late_arrivals_by_value_type.csv`, `part1/results/figures/fig_s12_availability_lag.png` |
| MIMIC-IV interval records and the worked infusion example | `part1/results/tables/s12_mimic_interval_record_clock.csv`, `s9_worked_example_infusion.csv` |
| Feature dictionary and item mappings | `part1/results/tables/s9_feature_dictionary.csv`, `s2_item_mappings.csv`, `s2_item_mappings_eicu_drugs.csv` |
| Reference pipelines, tuning and splits | `part1/results/tables/s10_reference_pipeline.csv`, `s10_reference_tuning_log.csv`, `s7_splits.csv`, `s7_split_grouping_check.csv` |
| Repeat stays and patient overlap | `part1/results/tables/s12_repeat_stays_patient_overlap.csv` |
| Outcome proxies, APACHE fields and diagnosis timing | `part1/results/tables/s12_outcome_proxies.csv`, `s12_apache_fields.csv`, `s12_diagnoses_by_timing.csv` |
| Audit of the reference pipelines | `part1/results/tables/s11_reference_audit_*.csv`, `part1/results/audit_card_reference_*.md` |
| AUROC, AUPRC, Brier score and calibration for every mechanism | `part2/results/tables/s5_inflation_all.csv`; by outcome `s7_inflation_mortality.csv`, `s7_inflation_long_stay.csv`, `s7_inflation_aki.csv`; `part2/results/figures/fig_s7_inflation_heatmap.png`, `fig_s7_forest_*_auroc.png` |
| Look-ahead decomposition | `part2/results/tables/s7_lookahead_decomposition.csv` |
| AKI endpoints (detected, complete ascertainment, hospital follow-up) | `part2/results/tables/s7_aki_endpoint_sensitivity.csv`, `s4_eicu_aki_followup_sensitivity.csv` |
| Alternative availability rules | `part2/results/tables/s7_availability_rule_sensitivity.csv` |
| APACHE fields, diagnoses and care limitation by timing | `part2/results/tables/s7_apache_fields.csv`, `s7_diagnoses_care_limitation_by_timing.csv` |
| Threshold chosen on the test set | `part2/results/tables/s5_threshold_effects.csv`, `s7_threshold_on_test.csv` |
| Execution order of every clean and leaky pipeline | `part2/results/tables/s3_execution_order.csv`, `s4_block_predictors_and_source_fields.csv`, `s4_split_linkage.csv` |
| Detection by case, evidence level and rule set | `part2/results/tables/s6_detection_by_case.csv`, `s6_detection_summary.csv`, `s6_detection_coverage.csv`, `part2/results/figures/fig_s6_detection_matrix.png` |
| Negative controls | `part2/results/tables/s6_negative_control_findings.csv`, `s6_negative_controls_adjudicated.csv` |
| Literature flow | `part3/results/tables/s2_literature_flow.csv` |
| Automated reporting categories and codebook | `part3/results/tables/s3_automated_reporting_categories.csv`, `s3_codebook_v2.csv`, `s3_codebook_v1_v2_changes.csv`, `s3_category_definitions.csv`, `part3/results/codebook_v2.md` |
| Paper-level automated categories with evidence sentences | `part3/results/paper_level_indicators_v2.csv` |
| Agreement with language-model codes (descriptive) | `part3/results/tables/s4_agreement_automated_v1_vs_language_model.csv`, `s4_comparison_sample.csv` |
| Reported AUROC by described practice | `part3/results/tables/s4_auroc_unadjusted.csv`, `s4_auroc_adjusted.csv`, `s4_auroc_by_outcome.csv`, `s4_auroc_analysis_populations.csv`, `part3/results/figures/fig_s4_auroc_by_practices.png` |
| Inflation by study size and additivity | `part3/results/tables/s5_size_dependence.csv`, `s6_additivity.csv`, `part3/results/figures/fig_s5_size_dependence.png` |
| Operational example | `part3/results/tables/s7_operational_illustrations.csv`, `s7_binormal_check.csv` |
| ICU-LEAK checklist with controlled effects | `part3/results/tables/s8_icu_leak_checklist.csv` |

## Reproducing the study

The three notebooks ran in about two hours on a Windows laptop (Python 3.11.5, scikit-learn 1.9.1,
icu-leakage-check 2.1.0; 76, 41 and 3 minutes). The exact versions of every package are in each manifest.

1. Request access to [MIMIC-IV v2.2](https://physionet.org/content/mimiciv/2.2/) and
   [eICU-CRD v2.0](https://physionet.org/content/eicu-crd/2.0/) on PhysioNet.
2. Create an environment and a kernel:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate            # Windows
   # source .venv/bin/activate       # macOS or Linux
   pip install "icu-leakage-check[fast]==2.1.0" matplotlib scipy jupyter ipykernel
   python -m ipykernel install --user --name icu-leakage-check --display-name "Python (icu-leakage-check)"
   ```

3. Run the notebooks in order with that kernel, setting the database paths in the first code cell of each
   (or the environment variables it reads). Each notebook checks the manifest of the previous part before it
   starts, and Parts 2 and 3 keep finished jobs, so an interrupted run resumes where it stopped. Part 3
   reuses the literature snapshot frozen on 16 October 2026, which is not redistributed; the notebook checks
   it against the digest in its manifest, and every study can be retrieved from Europe PMC with the
   identifiers in `literature/literature_records_screening.csv`.
4. Compare your outputs with the published ones: aggregate tables should agree to the reported precision,
   and `verify_results.py` checks the published files against their manifests.

## What is not included

* **Patient-level data and outputs.** MIMIC-IV and eICU-CRD are available only to credentialed users under
  the PhysioNet data use agreement, so cohorts, event logs, feature tables, experiment inputs and row-level
  audit reports are not shared. The manifests list their hashes only.
* **Full texts** of the screened studies.

## Literature material

`literature/` holds the search query, the screening decision of every record, both codebook versions and the
coding sheets of the 174-study comparison sample. In the coding sheets, the columns named `I01_human` to
`I17_human` hold **language-model codes**, not human codes; see
[`literature/README.md`](literature/README.md). Paper-level values describe what a report says, not what its
authors did, and must not be used to judge individual studies.

## How to cite

Please cite the study and the software; see *How to cite* in the
[repository README](https://github.com/Krutarth007/icu-leakage-check#how-to-cite).
