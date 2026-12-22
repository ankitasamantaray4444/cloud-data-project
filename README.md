# Cloud Service Providers - Data Cleaning & Transformation

Python/Pandas pipeline that turns messy cloud billing, usage, incident and ticket data into clean tables and FinOps / SRE analytics.

## Run (Colab or local, ~10 seconds)
```bash
pip install -r requirements.txt
python run_pipeline.py --regen      # generate messy data -> clean -> validate -> transform -> charts
python tests/test_sample_row.py     # sir's sample row must equal the Expected Cleaned Dataset
streamlit run app_dashboard.py      # optional dashboard (pip install streamlit)
```

## Folder map
| Path | What |
|---|---|
| `src/generate_data.py` | reference tables + messy raw data (usage, tickets, incidents, status page, SIEM) |
| `src/clean_rules.py` | cleaning scenarios 1-20, one function per rule, audit log |
| `src/transforms.py` | transformation scenarios T1-T20 |
| `src/quality.py` | assertion-style data quality checks |
| `notebooks/01-04_*.ipynb` | generate, clean, transform, visualize (run from repo folder; in Colab upload/clone the repo first) |
| `run_pipeline.py` | runs everything, writes `data/cleaned`, `data/analytics`, `reports/figures` |
| `reports/REPORT.md` | report text + before/after + assumptions + viva Q&A |

## Scenario coverage
**Cleaning (20/20):** 1 account IDs, 2 timestamps->UTC, 3 SKU/service, 4 units->seconds, 5 cost, 6 region, 7 dedup, 8 free-tier/credit, 9 anomalies, 10 env tags, 11 resource IDs + orphans, 12 PII masking + severity, 13 incident linkage, 14 price versioning, 15 FX, 16 idle detection, 17 purchase option, 18 allocation (UNALLOCATED), 19 SLA marking, 20 clock-skew correction.
**Transformation (18/20):** T1-T13, T15-T17, T19, T20. Not implemented: T14 (needs external benchmark data) and T18 (needs a second provider's schema) - listed as future work.

## Assumptions (state these in the viva)
1. Hour `25:05` is a typo -> `01:05` on the same date (25 mod 24), as in the PDF's expected output.
2. Region: the PDF's expected output prints `apsouth-1` for the sample row, so the raw value `apsouth 1` is mapped to exactly `apsouth-1` (`STRICT_PDF_REGION = True` in `src/clean_rules.py`). All other rows use the standard slugs (`ap-south-1`, ...). Set the flag to `False` to get `ap-south-1` for the sample row too.
3. Naive timestamps are UTC; `+05:30` timestamps are converted to UTC.
4. Missing cost is imputed as list price x hours and flagged `is_missing_cost`; free-tier rows stay at 0.
5. Duplicate key = (Account, TS_UTC, SKU), first row kept.
6. Energy factors (T9), cost-to-serve ratio 72% (T17) and the 99.0% SLO (T5) are assumed values.
7. All data is synthetic (generator seed 42), including the injected errors.
