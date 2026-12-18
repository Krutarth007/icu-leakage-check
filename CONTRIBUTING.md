# Contributing to icu-leakage-check

Thank you for helping make clinical prediction research more trustworthy. Contributions of every size are
welcome: a bug report, a clearer sentence in the documentation, a registry for a new data source, a new
check, or an example from your own field.

## Never share patient-level data

Do not attach patient-level data, row-level audit reports or screenshots that show individual records to an
issue or a pull request, even from de-identified databases such as MIMIC-IV or eICU-CRD. Their data use
agreements do not allow it. A minimal synthetic example (the package's `icu_leakage_check.demo` and
`icu_leakage_check.benchmark` modules generate one in a few lines), the audit card of an aggregate result,
or the column names and types are enough to reproduce almost any problem.

## Report a bug or ask a question

Open an [issue](https://github.com/Krutarth007/icu-leakage-check/issues/new/choose) and include:

* the package version (`python -c "import icu_leakage_check as i; print(i.__version__)"`), Python version
  and operating system;
* the smallest code that shows the problem, on synthetic data;
* what you expected and what happened, with the full error message.

A false alarm or a missed leak is a bug. Please say which check fired or stayed silent, the evidence tier
(`masked`, `table`, `provenance`, `full`) and the rule set (`2.1` or `2.0`).

## Add a data source

Every supported database is described by a registry: its tables, the clinical time and the availability
time of each event, how dates are shifted, and which calendar variables are valid across patients. A new
registry can be written in JSON or YAML without changing the package; see
[`examples/custom_schema.json`](examples/custom_schema.json) and the *Supported data sources* and *Extending* sections of the
[user guide](docs/USER_GUIDE.md). When you contribute one, say where each clock comes from (the database
documentation, a paper, or your own checks) and set its verification status honestly (`validated`,
`documented` or `partial`).

## Propose a check

Each check answers one question about one leakage mechanism and says what evidence it used. A proposal is
most useful with:

1. the mechanism, ideally with a published example of it;
2. the evidence the check needs and the tier it belongs to;
3. a clean and a leaky synthetic case for the tests;
4. how often it should fire on clean pipelines.

Rule sets are frozen and hashed, so a new or changed check goes into a new rule set version; published
rule sets never change.

## Development setup

```bash
git clone https://github.com/Krutarth007/icu-leakage-check.git
cd icu-leakage-check
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

Please add tests for new behaviour, keep the public API backward compatible, and add a line to
[`CHANGELOG.md`](CHANGELOG.md).

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Make your change with tests and documentation.
3. Run `pytest` and make sure it passes.
4. Open the pull request and describe what it changes and why.

The `study/` folder holds the published results of a fixed analysis and is not edited by pull requests; to
report a problem with a study result, please open an issue.

## Code of conduct

Be respectful and constructive. Critique methods, not people: the purpose of this project is to help
researchers find leakage, not to judge individual studies or their authors.
