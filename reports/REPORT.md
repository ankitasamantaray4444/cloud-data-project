# Cloud Service Providers - Data Cleaning & Transformation (Project Report)

## 1. Problem
Cloud data arrives from many systems with inconsistent account IDs, timestamp zones, SKU names and units. This breaks chargeback, cost optimisation and reliability analytics.

## 2. Approach
Raw (synthetic) data -> 20 cleaning rules (with audit log) -> quality checks -> 18 transformations -> charts/dashboard.
Tools: Python, Pandas, NumPy, scikit-learn, Matplotlib, GitHub, Colab (optional Streamlit).

## 3. Data
`usage_raw.csv` 5,150 rows (5,000 + 150 injected duplicates) with mixed-case accounts, 4 timestamp formats (incl. +05:30 and hour 25), SKU/region spelling variants, sec/min/hrs units, INR/USD/EUR costs with symbols, 1% missing cost, spikes. Also tickets (with emails/phones), incidents, status page, SIEM events and reference tables.

## 4. Before vs after (from `data/analytics/audit_log.json`)
| Check | Before | After |
|---|---|---|
| Rows | 5,150 | 4,999 (151 duplicates removed: 150 injected + 1 key collision) |
| Account IDs changed to standard format | 3,873 rows | 0 non-standard |
| Timestamps | 4 formats, 1 impossible hour, 1,315 with +05:30 | one UTC format, 0 NaT |
| SKU names renamed to catalog | 3,768 | 0 unknown |
| Usage units converted to seconds | 3,427 | seconds only |
| Costs with symbols/commas | 4,939 | numeric INR; 991 FX-converted |
| Region variants fixed | 3,922 | 3 standard slugs |
| Missing cost | 50 | imputed (price x hours) and flagged |
| Unallocated (account not in master) | 377 rows (7.54%) | tagged UNALLOCATED |
| Orphan / invalid resource IDs | 359 / 92 | flagged |
| Tickets with PII | 72 | masked as [EMAIL]/[PHONE] |
| Incidents linked to usage | 0 | 40 / 40 |
| Status-page clock skew | ~91 s | corrected |
All 11 quality checks pass (`data/analytics/quality_checks.csv`).

## 5. Key results
See `data/analytics/` and `reports/figures/` (cost forecast, chargeback, anomalies, MTTA/MTTR). Highlights: chargeback by department/project, RI utilization vs coverage per region, SRE error budgets, unit cost per vCPU-hour, ranked optimisation backlog, ticket topics, churn-risk accounts, privacy-safe export (k >= 5).

## 6. Challenges and assumptions
See README (25:05, region slug, missing cost, key for duplicates, assumed factors).

## 7. Conclusion and future work
Real-time streaming pipeline, ML anomaly detection (IsolationForest), Prophet forecasting, multi-cloud schema (T18), benchmark comparison (T14).

## 8. Viva - quick answers
- Why UTC? One common reference so events and incidents join correctly.
- Why seconds? One base unit lets usage be summed and unit costs computed.
- How did you handle 25:05? Typo, 25 mod 24 = 01:05, same date, documented.
- Duplicates? Same Account + TS_UTC + SKU; first kept; count logged.
- Chargeback? Allocating cost to department/project via account master; unknown accounts go to UNALLOCATED.
- Cleaning vs transformation? Cleaning fixes errors; transformation reshapes clean data into metrics.
- Anomalies? Per-account z-score > 3, plus effective rate > 3x list price.
