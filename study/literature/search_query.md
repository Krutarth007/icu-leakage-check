# Europe PMC search (frozen 16 October 2026)

Endpoint: `https://www.ebi.ac.uk/europepmc/webservices/rest/search` (resultType=core, format=json,
pageSize=1000, cursor-based paging). Open-access full texts were retrieved from the `fullTextXML`
endpoint for records with a PubMed Central identifier. Records returned: 3,957; unique after
deduplication: 3,859.

Query (copy and paste into the Europe PMC search box or the `query` parameter):

```
(TITLE:"MIMIC-IV" OR ABSTRACT:"MIMIC-IV" OR TITLE:"MIMIC IV" OR ABSTRACT:"MIMIC IV" OR TITLE:"MIMIC-4" OR ABSTRACT:"MIMIC-4" OR TITLE:"eICU" OR ABSTRACT:"eICU" OR TITLE:"eICU-CRD" OR ABSTRACT:"eICU-CRD" OR TITLE:"eICU Collaborative Research Database" OR ABSTRACT:"eICU Collaborative Research Database") AND (TITLE:predict* OR ABSTRACT:predict* OR TITLE:prognos* OR ABSTRACT:prognos* OR TITLE:nomogram* OR ABSTRACT:nomogram* OR TITLE:"machine learning" OR ABSTRACT:"machine learning" OR TITLE:"deep learning" OR ABSTRACT:"deep learning" OR TITLE:"risk score" OR ABSTRACT:"risk score" OR TITLE:"early warning" OR ABSTRACT:"early warning" OR TITLE:"risk model" OR ABSTRACT:"risk model") AND FIRST_PDATE:[2020-08-01 TO 2026-09-30] AND (SRC:MED OR SRC:PMC OR SRC:PPR)
```

Deduplication, screening rules and the sections coded are described in Online Resource 1, Text S4,
of the article. The screening decision of every unique record is in
`literature_records_screening.csv`.
