"""One command runs everything:  python run_pipeline.py"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent / "src"))
import generate_data, clean_rules as cr, transforms as tf, quality

ROOT = Path(__file__).parent
RAW, REF, CLEAN, AN, FIG = (ROOT / "data/raw", ROOT / "data/reference", ROOT / "data/cleaned", ROOT / "data/analytics", ROOT / "reports/figures")
for p in (RAW, REF, CLEAN, AN, FIG): p.mkdir(parents=True, exist_ok=True)

if not (RAW / "usage_raw.csv").exists() or "--regen" in sys.argv:
    fx = generate_data.build_reference(); generate_data.build_raw(fx)

raw = pd.read_csv(RAW / "usage_raw.csv", dtype=str)
ref = {"master": pd.read_csv(REF / "account_master.csv"), "catalog": pd.read_csv(REF / "sku_catalog.csv"),
       "price": pd.read_csv(REF / "price_list.csv"), "region_map": pd.read_csv(REF / "region_map.csv"),
       "fx": pd.read_csv(REF / "fx_rates.csv"), "inventory": pd.read_csv(REF / "resource_inventory.csv", dtype=str, keep_default_na=False)}

# ---------- CLEAN ----------
clean, log = cr.clean_usage(raw, ref)
tickets, tlog = cr.clean_tickets(pd.read_csv(RAW / "tickets_raw.csv", dtype=str)); log.update(tlog)
inc = cr.clean_incidents(pd.read_csv(RAW / "incidents_raw.csv", dtype=str))
inc["Region"] = cr.clean_region(inc["Region"], ref["region_map"])
status, offset = cr.correct_skew(inc, pd.read_csv(RAW / "status_page_raw.csv", dtype=str)); log["20_status_page_clock_offset_sec"] = float(offset)
links = cr.link_incidents(inc, clean); log["13_incidents_with_link"] = int(links["Incident_ID"].nunique()); log["13_incidents_total"] = len(inc)
inc, clean = cr.mark_sla(inc, status, clean); log["19_sla_breaches"] = int(inc["sla_breach"].sum()); log["19_usage_rows_in_outage"] = int(clean["sla_event"].sum())
inv_raw = pd.read_csv(REF / "resource_inventory.csv", dtype={"Resource_ID": str}).fillna("")
inv = cr.prepare_inventory(inv_raw, clean); log["16_idle_resources"] = int(inv["is_idle"].sum())

clean.to_csv(CLEAN / "usage_clean.csv", index=False)
tickets.to_csv(CLEAN / "tickets_clean.csv", index=False); inc.to_csv(CLEAN / "incidents_clean.csv", index=False)
links.to_csv(CLEAN / "incident_links.csv", index=False); status.to_csv(CLEAN / "status_page_clean.csv", index=False); inv.to_csv(CLEAN / "inventory_clean.csv", index=False)
qc = quality.run_checks(clean); qc.to_csv(AN / "quality_checks.csv", index=False)
json.dump(log, open(AN / "audit_log.json", "w"), indent=2)
print("AUDIT LOG:", json.dumps(log, indent=1)); print(qc.to_string(index=False))
assert qc["passed"].all(), "data quality check failed"

# ---------- TRANSFORM ----------
cat = ref["catalog"]
daily, monthly = tf.t01_cubes(clean); daily.to_csv(AN / "T01_cost_cube_daily.csv", index=False); monthly.to_csv(AN / "T01_cost_cube_monthly.csv", index=False)
out = {"T02_chargeback": tf.t02_chargeback(clean),
       "T03_ri_utilization": tf.t03_ri(clean, pd.read_csv(REF / "ri_commitments.csv")),
       "T04_rightsizing": tf.t04_rightsizing(inv, clean),
       "T05_sre_kpis": tf.t05_sre(inc), "T06_mtta_mttr": tf.t06_mtta_mttr(inc),
       "T07_anomaly_features": tf.t07_anomaly_features(clean), "T08_unit_cost": tf.t08_unit_cost(clean, cat),
       "T09_carbon": tf.t09_carbon(clean, cat, pd.read_csv(REF / "emission_factors.csv")),
       "T10_forecast": tf.t10_forecast(clean), "T11_tag_scorecard": tf.t11_tag_scorecard(inv, ref["master"]),
       "T12_finops_kpis": tf.t12_finops(clean)}
out["T13_optimization_backlog"] = tf.t13_backlog(inv, out["T04_rightsizing"], clean)
out["T15_ticket_topics"], tk = tf.t15_ticket_topics(tickets); tk.to_csv(CLEAN / "tickets_clustered.csv", index=False)
out["T16_churn_risk"] = tf.t16_churn(clean); out["T17_unit_economics"] = tf.t17_unit_economics(clean)
sec, corr = tf.t19_security_cost(clean, pd.read_csv(RAW / "siem_events_raw.csv")); out["T19_security_vs_cost"] = sec
out["T20_privacy_safe_extract"] = tf.t20_privacy_extract(clean)
for k, v in out.items(): v.to_csv(AN / f"{k}.csv", index=False)
print("\nT01 daily cube rows:", len(daily), "| security/cost correlation:", corr)
for k in ["T02_chargeback", "T03_ri_utilization", "T05_sre_kpis", "T08_unit_cost", "T12_finops_kpis", "T17_unit_economics"]:
    print(f"\n{k}\n", out[k].head(8).to_string(index=False))

# ---------- CHARTS ----------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
f = out["T10_forecast"]; fig, ax = plt.subplots(figsize=(9, 4))
for t, g in f.groupby("Type"): ax.plot(g["Date"], g["Cost_INR"], label=t, linestyle="-" if t == "actual" else "--")
ax.set_title("Daily cloud cost (INR) - actual vs 30-day forecast"); ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "cost_forecast.png", dpi=130); plt.close(fig)
cb = out["T02_chargeback"].groupby("Dept")["Cost_INR"].sum().sort_values()
fig, ax = plt.subplots(figsize=(6, 4)); cb.plot.barh(ax=ax); ax.set_title("Chargeback by department (INR)"); fig.tight_layout(); fig.savefig(FIG / "chargeback.png", dpi=130); plt.close(fig)
a = out["T07_anomaly_features"]; fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(a["Date"], a["cost"]); ax.scatter(a[a["flag"]]["Date"], a[a["flag"]]["cost"], color="red", label="anomaly"); ax.set_title("Daily cost with anomalies"); ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "anomalies.png", dpi=130); plt.close(fig)
m = out["T06_mtta_mttr"]; fig, ax = plt.subplots(figsize=(7, 4)); ax.plot(m["Week"], m["MTTA_min"], marker="o", label="MTTA"); ax.plot(m["Week"], m["MTTR_min"], marker="o", label="MTTR"); ax.set_title("Incident MTTA / MTTR (minutes) by week"); ax.legend(); plt.xticks(rotation=30); fig.tight_layout(); fig.savefig(FIG / "mtta_mttr.png", dpi=130); plt.close(fig)
print("\nDone. Outputs in data/cleaned, data/analytics, reports/figures")
