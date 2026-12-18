# Examples

| File | What it does | Data needed |
|---|---|---|
| `icu-leakage-check demo` (command) | Leaky and clean pipelines on simulated ICU data | None |
| `any_dataset_custom_registry.py` with `custom_schema.json` | Describes a hospital EHR the package has no registry for, builds a clean and a leaky pipeline, and audits the leaky one as a reviewer (table only) and as its developer (full provenance) | None (simulated); your own extract |
| `meds_task.py` | Audits a prediction task on a MEDS dataset | None (simulated); any MEDS dataset |
| `fhir_bulk_export.py` | Two-clock events from an HL7 FHIR R4 export, leakage-safe features and an audit | None (simulated); a FHIR bulk export or Bundle |
| `aki_labels.py` | KDIGO creatinine AKI labels with ascertainment status, observed versus naive prevalence, and the label audit | None (simulated); creatinine from any registry |
| `eicu_mortality_24h.py` | 24-hour in-hospital mortality on eICU-CRD, clean and leaky, audited and compared | eICU-CRD 2.0 |
| `mimic_iv_mortality_24h.py` | The same on MIMIC-IV (hosp and icu modules) | MIMIC-IV 2.2 or later |
| `audit_config.json` | A configuration file for `icu-leakage-check audit --config` | Your own feature table |

The four simulated examples run in under a minute each with no download:

```bash
python any_dataset_custom_registry.py --out custom_audit
python meds_task.py --out meds_audit
python fhir_bulk_export.py --out fhir_audit
python aki_labels.py --out aki_audit
```

Both database examples write HTML and JSON reports, a performance table and an inflation table
to the output folder. Only aggregate results are written.

```bash
pip install "icu-leakage-check[fast]"

python eicu_mortality_24h.py --root "C:/path/to/eicu-collaborative-research-database-2.0" --out eicu_audit --max-stays 5000
python mimic_iv_mortality_24h.py --root "C:/path/to/mimic-iv-2.2" --out mimic_audit --max-stays 5000
```

Drop `--max-stays` for the full cohort. On a laptop, convert the large tables to Parquet first:

```bash
icu-leakage-check convert --dataset eicu --root "C:/path/to/eicu-collaborative-research-database-2.0" --out "C:/path/to/eicu_parquet" --tables lab,vitalPeriodic,vitalAperiodic,patient
icu-leakage-check convert --dataset mimic-iv --root "C:/path/to/mimic-iv-2.2" --out "C:/path/to/mimic_parquet" --tables chartevents,labevents,icustays,admissions,patients,diagnoses_icd
```

and then pass the Parquet folder as `--root`.
