# icu-leakage-check

**Find out whether a clinical prediction model is predicting, or peeking.**

[![PyPI](https://img.shields.io/pypi/v/icu-leakage-check)](https://pypi.org/project/icu-leakage-check/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25401322.svg)](https://doi.org/10.5281/zenodo.25401322)
[![Python](https://img.shields.io/pypi/pyversions/icu-leakage-check)](https://pypi.org/project/icu-leakage-check/)
[![tests](https://github.com/Krutarth007/icu-leakage-check/actions/workflows/tests.yml/badge.svg)](https://github.com/Krutarth007/icu-leakage-check/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/Krutarth007/icu-leakage-check/blob/main/LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Krutarth007/icu-leakage-check/blob/main/tutorials/01_quickstart.ipynb)
[![Results explorer](https://img.shields.io/badge/results-interactive%20explorer-0b5cad)](https://krutarth007.github.io/icu-leakage-check/)

`icu-leakage-check` audits clinical machine learning pipelines for **data leakage**: information that
would not exist at the moment a prediction is made, or test patients who were also in training. It checks
the prediction table, the timing of every event the features were built from, the fitted pipeline and the
cohort and label definitions. It says what it verified and on what evidence, what it could only record as
declared and what it could not check at all, and it measures how much a leak inflates reported performance.

It works on any tabular clinical dataset and ships timing registries for **MIMIC-IV, MIMIC-III,
MIMIC-IV-ED, eICU-CRD, AmsterdamUMCdb, HiRID, SICdb, the Zigong infection database, OMOP, MEDS and HL7
FHIR R4**.

## Try it in one minute

```bash
pip install icu-leakage-check
icu-leakage-check demo
```

The demo builds two ICU mortality pipelines on simulated data, one built correctly and one that takes four
common shortcuts, audits both and compares them on the same test patients:

```text
LEAKY PIPELINE
Verdict: Leakage detected
Checks: 15 of 20 ran (4 fail, 0 warn, 11 pass); 5 not run; 0 error
[FAIL] CRITICAL event_timing [provenance]: 37,148 events recorded after the prediction time ...
[FAIL] CRITICAL hindsight_features [provenance]: 1 feature(s) flagged: unit_los_hours
[FAIL] CRITICAL preprocessing_fit [provenance]: 3 learned statistic(s) match all rows, including evaluation rows ...
[FAIL] HIGH     entity_overlap [data]: 125 patient identifiers (patient_id) appear in both 'train' and 'test' ...

CLEAN PIPELINE
Verdict: No leakage detected by the checks that ran
Checks: 20 of 20 ran (0 fail, 0 warn, 20 pass); 0 not run; 0 error

Test-set performance as each pipeline would report it
                       clean (honest)  leaky (as reported)
auroc                           0.829                0.998
```

Or open a notebook in your browser, nothing to install:

| Tutorial | What you will see | |
|---|---|---|
| [1. Find leakage in five minutes](https://github.com/Krutarth007/icu-leakage-check/blob/main/tutorials/01_quickstart.ipynb) | A leaky and a clean pipeline, what the audit finds and the audit card | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Krutarth007/icu-leakage-check/blob/main/tutorials/01_quickstart.ipynb) |
| [2. The 17 leakage mechanisms](https://github.com/Krutarth007/icu-leakage-check/blob/main/tutorials/02_seventeen_mechanisms.ipynb) | Each mechanism injected into a clean pipeline; which ones the prediction table alone reveals | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Krutarth007/icu-leakage-check/blob/main/tutorials/02_seventeen_mechanisms.ipynb) |
| [3. Audit your own pipeline](https://github.com/Krutarth007/icu-leakage-check/blob/main/tutorials/03_audit_your_own_pipeline.ipynb) | Describe a database, build features that cannot leak and audit them | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Krutarth007/icu-leakage-check/blob/main/tutorials/03_audit_your_own_pipeline.ipynb) |

All three use simulated data only.

## Why it matters

Seventeen leakage mechanisms, each a practice found in published ICU studies, were added one at a time to
leakage-safe reference pipelines on MIMIC-IV (57,460 ICU stays) and eICU-CRD (130,448 stays), for
in-hospital mortality, prolonged ICU stay and acute kidney injury, with logistic regression and gradient
boosting. Every leaky pipeline was then audited.

![How much each leak inflates AUROC, and whether the audit found it from the prediction table or needed provenance](https://raw.githubusercontent.com/Krutarth007/icu-leakage-check/main/docs/assets/results_at_a_glance.png)

* **Content leaks are large.** Discharge fields raised AUROC by up to 0.274, a look-ahead window by up to
  0.195, an observed-outcome column by up to 0.156 and care-limitation documentation by up to 0.081.
* **Procedural leaks are small in full cohorts but large in small studies.** Oversampling before the split
  raised AUROC by up to 0.218 for mortality and 0.413 for AKI in simulated 500-stay studies.
* **Most leaks are invisible in the prediction table.** With provenance and pipeline objects the audit
  detected all 34 injected cases (17 per database), none through declarations alone; from the prediction
  table alone it detected 14.

**[Explore every result interactively](https://krutarth007.github.io/icu-leakage-check/)**: AUROC
inflation by mechanism, outcome, model and database; detection by evidence level; inflation by study
size; and the ICU-LEAK checklist, downloadable as a form.

## How it works: two clocks and provenance

![A laboratory value charted before the prediction time can become available only after it](https://raw.githubusercontent.com/Krutarth007/icu-leakage-check/main/docs/assets/two_clocks.png)

A laboratory value is charted at the time its specimen was drawn but may be resulted hours later.
`icu-leakage-check` keeps **both clocks** for every event, the clinical time and the availability time,
and checks every feature against the prediction time on the availability clock. Most consequential leaks
leave no trace in the final feature table; they are found by comparing the **provenance** of each feature
(the source events, the feature-building function and the fitted pipeline) with the prediction time.

The audit uses whatever evidence you give it, and every finding says which kind it rests on:

| Evidence | Inputs | Typical holder |
|---|---|---|
| **table** | features, label, split, identifiers, prediction time | anyone who receives the prediction table |
| **provenance** | source events with both clocks, feature-building function, fitted preprocessing, scores and threshold, tuning log, cohort flow, label ascertainment | the developer |
| **declaration** | the analyst's statements about practices that left no trace | the developer, signed off by governance |

## Use it on your pipeline

```python
from icu_leakage_check import audit

result = audit(features, label="died", split="split",
               patient_id="patient_id", index_time="prediction_time")
print(result.summary())
result.coverage()                    # which checks ran, and which input each missing one needs
result.to_card("audit_card.md")      # one page for a paper, model card or registry entry
result.to_html("leakage_report.html")
result.raise_for_problems("high", basis="verified")   # fail a test or CI job on a real leak
```

Add provenance to unlock the timing and pipeline checks, and audit the same pipeline at two levels of
evidence:

```python
from icu_leakage_check import audit_modes

results = audit_modes(df, "died", "split", dataset="eicu", index_time="index_offset",
                      events=provenance, preprocessor=fitted_pipeline)
results["table"].summary()       # what the prediction table alone shows
results["full"].summary()        # everything supplied
```

Build features that cannot leak in the first place:

```python
from icu_leakage_check import read_table, events_from_table, build_window_features

lab = read_table(root, "lab", "eicu")
events = events_from_table(lab, "lab", "eicu")      # the registry knows which column is the result time
features, provenance = build_window_features(events, index, window=1440, return_provenance=True)
```

The [user guide](https://github.com/Krutarth007/icu-leakage-check/blob/main/docs/USER_GUIDE.md) covers
every input, check and option; [`docs/HOW_IT_WORKS.md`](https://github.com/Krutarth007/icu-leakage-check/blob/main/docs/HOW_IT_WORKS.md)
explains how each check decides.

## What it checks

Twenty checks in five families, run with a frozen and hashed rule set:

| Family | Checks |
|---|---|
| Split integrity | `entity_overlap`, `site_overlap`, `duplicate_records`, `temporal_order` |
| Timing and event sequence | `event_timing`, `truncation_invariance` |
| Feature content and hindsight | `hindsight_features`, `outcome_proxies`, `single_feature_dominance`, `missingness_proxy` |
| Cohort and label definition | `outcome_timing`, `eligibility_timing`, `cohort_selection`, `label_ascertainment` |
| Pipeline and evaluation | `preprocessing_fit`, `feature_selection`, `synthetic_samples`, `model_selection`, `threshold_selection`, `declarations` |

```bash
icu-leakage-check checks              # every check with the inputs it needs
icu-leakage-check taxonomy --full     # every leakage type with an example and a remedy
icu-leakage-check datasets            # the built-in timing registries
```

## The ICU-LEAK checklist

One yes-or-no question per mechanism, for authors, peer reviewers, regulators and procurement or
governance teams. It is separate from the software, so it can be answered for any model, including
proprietary models that nobody outside the developer can audit; `checklist(result)` pre-fills what an
audit verified.

```bash
icu-leakage-check checklist --out icu_leak_checklist.md
```

The checklist is also in [`docs/CHECKLIST.md`](https://github.com/Krutarth007/icu-leakage-check/blob/main/docs/CHECKLIST.md)
and in the [results explorer](https://krutarth007.github.io/icu-leakage-check/#checklist), with the
controlled effect of each item and a fillable Markdown form.

## Repository map

```
icu-leakage-check/
├── src/icu_leakage_check/   the package (pip install icu-leakage-check)
├── tests/                   105 tests, run on every push
├── tutorials/               three notebooks that run in Colab on simulated data
├── examples/                scripts for a custom EHR, MEDS, FHIR, KDIGO AKI labels, MIMIC-IV and eICU-CRD
├── docs/                    user guide, how each check works, data sources, checklist, mechanisms,
│                            rule sets, and the interactive results explorer (index.html)
└── study/                   the MIMIC-IV and eICU-CRD study: notebooks, aggregate results,
                             hash-chained manifests and literature material
```

## Reproduce the study

The three study notebooks, their aggregate results and SHA-256 manifests are in
[`study/`](https://github.com/Krutarth007/icu-leakage-check/tree/main/study), with instructions to rerun
them from the raw databases (credentialed access through PhysioNet) and a script that checks every
distributed result file against its manifest. No patient-level data are included.

## How to cite

If icu-leakage-check, the ICU-LEAK checklist or the study results help your work, please cite the software
and the study. GitHub's **Cite this repository** button (from
[`CITATION.cff`](https://github.com/Krutarth007/icu-leakage-check/blob/main/CITATION.cff)) gives the
software reference in APA and BibTeX.

Software (version 2.1.0, release R1, archived at Zenodo):

> Patel K (2026) icu-leakage-check: leakage audit for clinical prediction pipelines, version 2.1.0. Zenodo.
> https://doi.org/10.5281/zenodo.25401323

```bibtex
@software{patel_icu_leakage_check_2026,
  author    = {Patel, Krutarth},
  title     = {icu-leakage-check: leakage audit for clinical prediction pipelines},
  version   = {2.1.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25401323},
  url       = {https://doi.org/10.5281/zenodo.25401323},
  license   = {MIT}
}
```

To cite every version of the software rather than this one, use the concept DOI
[10.5281/zenodo.25401322](https://doi.org/10.5281/zenodo.25401322).

Study:

> Patel K, Nirmal N, Vora D, Beedala P, Mehta H (2026) Provenance-based auditing of data leakage in ICU
> prediction models: controlled experiments on 17 mechanisms in MIMIC-IV and eICU-CRD and an exploratory
> literature screen.

The full study reference and DOI will be added here on publication.

## Contributing

Bug reports, new data-source registries and new checks are welcome; see
[`CONTRIBUTING.md`](https://github.com/Krutarth007/icu-leakage-check/blob/main/CONTRIBUTING.md).
MIMIC, eICU-CRD and the other credentialed databases must stay on your own machine: never attach
patient-level data to an issue or pull request.

## Licence

MIT. See [`LICENSE`](https://github.com/Krutarth007/icu-leakage-check/blob/main/LICENSE). Changes are listed
in [`CHANGELOG.md`](https://github.com/Krutarth007/icu-leakage-check/blob/main/CHANGELOG.md).
