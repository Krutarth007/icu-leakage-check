# Tutorials

Three notebooks, each runnable in the browser with Google Colab or locally. All use **simulated data**, so
nothing needs to be downloaded and no credentialed access is required. Each notebook is saved with its
outputs, so you can also read it on GitHub without running anything.

| Notebook | You will learn | Time | Run |
|---|---|---|---|
| [1. Find leakage in five minutes](01_quickstart.ipynb) | What a leaky and a clean pipeline look like to the audit, how much the leak inflates AUROC, and how to read and share the audit card | 5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Krutarth007/icu-leakage-check/blob/main/tutorials/01_quickstart.ipynb) |
| [2. The 17 leakage mechanisms](02_seventeen_mechanisms.ipynb) | Each mechanism injected into a clean pipeline, which ones the prediction table alone reveals and which need provenance, and how many false alarms the clean pipeline raises | 10 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Krutarth007/icu-leakage-check/blob/main/tutorials/02_seventeen_mechanisms.ipynb) |
| [3. Audit your own pipeline](03_audit_your_own_pipeline.ipynb) | Describe a database the package does not know, turn tables into two-clock events, build features that cannot leak, split by patient and audit the result | 15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Krutarth007/icu-leakage-check/blob/main/tutorials/03_audit_your_own_pipeline.ipynb) |

## Run locally

```bash
pip install "icu-leakage-check>=2.1.0" matplotlib jupyter
jupyter notebook tutorials/
```

The first cell of each notebook installs the package (it does nothing when it is already installed), so the
notebooks also run as they are in Colab, Kaggle or any hosted Jupyter service.

## Next steps

* The [user guide](../docs/USER_GUIDE.md) covers every input, check and data source.
* [`examples/`](../examples) has scripts for MIMIC-IV, eICU-CRD, MEDS, FHIR and a custom hospital registry.
* The [interactive results explorer](https://krutarth007.github.io/icu-leakage-check/) shows how much each
  mechanism inflated performance on MIMIC-IV and eICU-CRD.
