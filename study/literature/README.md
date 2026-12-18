# Literature material

The exploratory literature screen uses a literature snapshot frozen on 16 October 2026 and the coding made
for the first version of the study. The full texts are not redistributed; every study can be retrieved from
Europe PMC with the identifiers given here.

| File | Content |
|---|---|
| `search_query.md` | The Europe PMC query, limits and retrieval settings |
| `literature_records_screening.csv` | The 3,859 unique records, with identifiers, citation counts, open-access status, the screening decision (`included`, `exclusion`), study type and text source |
| `codebook_v1.md` | Codebook version 1 (indicators I01 to I17) |
| `codebook_v2.md` | Codebook version 2, used for the reported results: I06, I07 and I09 corrected to the clinical definitions, other rules unchanged |
| `coding_sheet_TEMPLATE.csv` | The 174 studies of the comparison sample with the automated (version 1) values and evidence sentences |
| `coding_sheet_coder1.csv` | The same 174 studies with the automated values and the language-model codes |
| `coding_sheet_BLIND_random100.csv` | The random sample of 100 studies, coded blind to the automated values |
| `coding_sheet_VERIFY_enriched74.csv` | The 74 studies flagged by the automated rules (enriched), coded with the automated value visible; not used in the reported results |

**Important: the columns named `I01_human` to `I17_human` hold language-model codes, not human codes.**
They were produced by Claude Opus 5.5 (Anthropic; Claude application, default settings, 18 October 2026),
one study at a time, from a structured extract of the open-access full text. The column names come from
the original coding template and were kept so that the notebooks read the sheets unchanged. No human
coding was done. The language-model codes of the random sample of 100 studies are used only to describe
agreement with the automated rules
(`../results/part3/results/tables/s4_agreement_automated_v1_vs_language_model.csv`); the 74 enriched
studies are not used, and the codes are not a reference standard.

Paper-level values, automated or language-model, describe what a report says, not what its authors did.
They are screening results with known disagreement and must not be used to judge individual studies or
their authors.
