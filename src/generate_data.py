"""Step 1 - Create reference tables and MESSY synthetic raw data (with injected errors)."""
import random
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, REF = ROOT / "data/raw", ROOT / "data/reference"
random.seed(42); np.random.seed(42)

N = 5000
BASE = pd.Timestamp("2026-03-01")
SKUS = {  # sku: (service, vcpu, INR per hour on price list v1)
    "VM-STD-4": ("Compute", 4, 332.0), "VM-STD-8": ("Compute", 8, 664.0),
    "BLOB-HOT": ("Storage", 0, 149.4), "DB-SQL-2": ("Database", 2, 539.5)}
REGIONS = ["ap-south-1", "us-east-1", "eu-west-1"]
ACCOUNTS = [f"ACCT-{i:03d}" for i in range(1, 41)]
EXTRA = ["ACCT-041", "ACCT-042", "ACCT-043"]          # not in master -> UNALLOCATED
DEPTS = ["Eng", "Data", "Sales", "HR"]
PROJECTS = ["web", "etl", "crm", "payroll", "ml", "mobile"]


def build_reference():
    REF.mkdir(parents=True, exist_ok=True)
    master = pd.DataFrame({
        "Account": ACCOUNTS,
        "Dept": [DEPTS[i % 4] for i in range(40)],
        "Project": [PROJECTS[i % 6] for i in range(40)],
        "Owner": [f"owner{i:02d}" for i in range(1, 41)]})
    master.to_csv(REF / "account_master.csv", index=False)

    cat = pd.DataFrame([{"SKU": k, "Service": v[0], "vCPU": v[1]} for k, v in SKUS.items()])
    cat.to_csv(REF / "sku_catalog.csv", index=False)

    rows = []   # price list versioning: +5% from 2026-03-16
    for k, v in SKUS.items():
        rows.append({"SKU": k, "Rate_INR_hr": v[2], "Valid_From": "2026-01-01", "Valid_To": "2026-03-15"})
        rows.append({"SKU": k, "Rate_INR_hr": round(v[2] * 1.05, 2), "Valid_From": "2026-03-16", "Valid_To": "2026-12-31"})
    pd.DataFrame(rows).to_csv(REF / "price_list.csv", index=False)

    rmap = []
    for r in REGIONS:
        for v in {r, r.replace("-", " "), r.replace("-", ""), r.upper(), r.replace("-", "_")}:
            rmap.append({"Variant": v.lower(), "Region": r})
    pd.DataFrame(rmap).drop_duplicates().to_csv(REF / "region_map.csv", index=False)

    days = pd.date_range("2026-03-01", "2026-03-31")
    fx = pd.DataFrame({"Date": days, "USD_INR": np.round(83 + np.random.randn(len(days)).cumsum() * 0.1, 2),
                       "EUR_INR": np.round(90 + np.random.randn(len(days)).cumsum() * 0.1, 2)})
    fx.to_csv(REF / "fx_rates.csv", index=False)

    pd.DataFrame({"Region": REGIONS, "kgCO2_per_kWh": [0.71, 0.38, 0.28]}).to_csv(REF / "emission_factors.csv", index=False)
    return fx


def rate_on(sku, ts):
    return SKUS[sku][2] * (1.05 if ts >= pd.Timestamp("2026-03-16") else 1.0)


# ---------------- messy helpers ----------------
def m_account(a): return random.choice([a, a.lower(), " " + a + " ", a.title()])
def m_sku(s): return random.choice([s, s.replace("-", "_"), s.replace("-", "").title(), s.lower()])
def m_region(r): return random.choice([r, r.replace("-", " "), r.replace("-", ""), r.upper()])
def m_ts(t):
    return random.choice([t.strftime("%Y-%m-%d %H:%M:%S+00:00"), t.strftime("%Y/%m/%d %H:%M"),
                          t.strftime("%d-%m-%Y %I:%M %p"),
                          (t + pd.Timedelta(minutes=330)).strftime("%Y-%m-%dT%H:%M:%S+05:30")])
def m_res(r): return random.choice([r, r.upper(), " " + r + " ", r.replace("-", "_")])
def m_env(e): return random.choice({"prod": ["prod", "production", "PRD", "Prod"],
                                     "dev": ["dev", "development", "DEV"],
                                     "staging": ["staging", "stage", "STG"]}[e])
def m_pur(p): return random.choice({"reserved": ["RI", "reserved", "Reserved Instance"],
                                     "spot": ["SPOT", "spot"], "on_demand": ["", "on-demand", "On Demand"]}[p])


def build_raw(fx):
    # --- resource inventory (with tags + CPU stats) ---
    res = []
    for i in range(200):
        sku = random.choice(list(SKUS))
        rid = "res-" + "".join(random.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=8))
        avg = random.choice([2, 3, 4, 12, 25, 40, 55, 70]) + random.random() * 3
        res.append({"Resource_ID": rid, "SKU": sku, "Account": random.choice(ACCOUNTS),
                    "Avg_CPU_7d": round(avg, 1), "Peak_CPU_7d": round(min(100, avg + random.randint(3, 40)), 1),
                    "Tag_Owner": random.choice(["", f"owner{random.randint(1, 40):02d}", f"owner{random.randint(1, 40):02d}"]),
                    "Tag_Environment": random.choice(["prod", "dev", "staging", ""]),
                    "Tag_Project": random.choice(["", random.choice(PROJECTS), random.choice(PROJECTS)])})
    inv = pd.DataFrame(res); inv.to_csv(REF / "resource_inventory.csv", index=False)
    rids = inv["Resource_ID"].tolist()

    fxd = fx.set_index("Date")
    rows, truth = [], []
    for i in range(N):
        sku = random.choice(list(SKUS)); svc = SKUS[sku][0]
        secs = random.randint(600, 86400)
        ts = BASE + pd.Timedelta(minutes=random.randint(0, 30 * 24 * 60))
        acct = random.choice(ACCOUNTS + EXTRA); region = random.choice(REGIONS)
        cost = round(secs / 3600 * rate_on(sku, ts), 2)
        if random.random() < 0.004: cost = round(cost * 25, 2)                 # injected cost spike
        note = random.choices(["", "FREETIER", "PROMO-CREDIT"], [0.9, 0.04, 0.06])[0]
        if note == "FREETIER": cost = 0.0
        unit, val = random.choice([("sec", secs), ("min", secs // 60), ("hrs", round(secs / 3600, 2))])
        usd = fxd.loc[ts.normalize(), "USD_INR"]; eur = fxd.loc[ts.normalize(), "EUR_INR"]
        style = random.random()
        if style < 0.8: cs = random.choice([f"Rs. {cost:,.2f}", f"{cost:,.2f}", f"INR {cost}", f"₹{cost:,.2f}"])
        elif style < 0.92: cs = f"USD {cost / usd:,.2f}"
        else: cs = f"€{cost / eur:,.2f}"
        r = random.random()
        rid = random.choice(rids) if r < 0.93 else ("res-" + "".join(random.choices("0123456789abcdef", k=8)) if r < 0.98 else "res-xyz")
        pur = random.choice(["reserved", "spot", "on_demand", "on_demand"])
        env = random.choice(["prod", "dev", "staging"])
        rows.append({"Usage_ID": f"U{6000 + i}", "Account": m_account(acct), "TS": m_ts(ts), "Service": svc,
                     "SKU": m_sku(sku), "Usage": f"{val:,}", "Unit": unit, "Cost": cs, "Region": m_region(region),
                     "Ticket_ID": random.choice(["", "", "", f"t-{random.randint(1, 99)}"]),
                     "Resource_ID": m_res(rid), "Env_Tag": m_env(env), "Purchase_Option": m_pur(pur), "Note": note})
        truth.append((ts, region, svc))
    raw = pd.DataFrame(rows)
    # the exact sample row from the sir's PDF is always row 0
    sample = {"Usage_ID": "U6001", "Account": "acct-009", "TS": "2026/03/10 25:05", "Service": "Compute", "SKU": "VMstd_4",
              "Usage": "12,000", "Unit": "sec", "Cost": "Rs. 1,200.50", "Region": "apsouth 1", "Ticket_ID": "t-77",
              "Resource_ID": rids[0], "Env_Tag": "prod", "Purchase_Option": "RI", "Note": ""}
    raw = pd.concat([raw.iloc[:1], pd.DataFrame([sample]), raw.iloc[2:]], ignore_index=True)   # replaces row U6001
    raw = pd.concat([raw, raw.sample(frac=0.03, random_state=1)], ignore_index=True)  # 3% duplicates
    raw.loc[raw.sample(frac=0.01, random_state=2).index.difference([1]), "Cost"] = None  # missing cost
    raw.to_csv(RAW / "usage_raw.csv", index=False)

    # --- incidents (anchored on real usage rows so linkage is possible) ---
    inc, pager, status = [], [], []
    for k in range(40):
        ts, region, svc = random.choice(truth)
        start = ts - pd.Timedelta(minutes=random.randint(10, 90))
        ack = start + pd.Timedelta(minutes=random.randint(2, 30))
        end = ack + pd.Timedelta(minutes=random.choice([random.randint(5, 45)] * 4 + [random.randint(60, 300)]))
        end = max(end, ts + pd.Timedelta(minutes=5))   # window must cover the anchor usage row
        sev = random.choice(["SEV1", "SEV2", "SEV3"])
        inc.append({"Incident_ID": f"INC-{100 + k}", "Service": svc, "Region": m_region(region),
                    "Severity": random.choice({"SEV1": ["Sev1", "P1", "critical"], "SEV2": ["Sev2", "P2", "high"],
                                               "SEV3": ["Sev3", "P3", "low"]}[sev]),
                    "Opened": start.strftime("%Y-%m-%d %H:%M:%S"), "Acked": ack.strftime("%Y-%m-%d %H:%M:%S"),
                    "Resolved": end.strftime("%Y-%m-%d %H:%M:%S")})
        if random.random() < 0.7:   # status page records the same outage, clock is ~90 s fast
            status.append({"Incident_ID": f"INC-{100 + k}", "Region": region, "Service": svc,
                           "Outage_Start": (start + pd.Timedelta(seconds=90 + random.randint(-5, 5))).strftime("%Y-%m-%d %H:%M:%S"),
                           "Outage_End": (end + pd.Timedelta(seconds=90 + random.randint(-5, 5))).strftime("%Y-%m-%d %H:%M:%S")})
    pd.DataFrame(inc).to_csv(RAW / "incidents_raw.csv", index=False)
    pd.DataFrame(status).to_csv(RAW / "status_page_raw.csv", index=False)

    # --- tickets with PII ---
    topics = {"billing": ["invoice shows wrong charge for compute", "bill too high this month refund needed", "unexpected cost spike on my invoice"],
              "outage": ["service down in region cannot connect", "outage database unavailable errors timeout", "VM not reachable instance down"],
              "access": ["cannot login password reset not working", "permission denied access role missing", "mfa locked out of console"],
              "quota": ["need quota increase for vcpu limit", "limit reached cannot launch more instances", "request higher quota storage"]}
    trows = []
    for i in range(1, 100):
        t = random.choice(list(topics)); txt = random.choice(topics[t])
        txt += random.choice(["", f" contact me at user{i}@corp.com", f" call 98{random.randint(10000000, 99999999)}", f" mail a.b{i}@x.org or 9{random.randint(100000000, 999999999)}"])
        trows.append({"Ticket_ID": f"t-{i}", "Account": m_account(random.choice(ACCOUNTS)), "Text": txt,
                      "Severity": random.choice(["Sev1", "P1", "critical", "Sev2", "P2", "Sev3", "low"]),
                      "Self_Help_Solved": random.choice(["yes", "no", "no", "Y"])})
    pd.DataFrame(trows).to_csv(RAW / "tickets_raw.csv", index=False)

    # --- reserved instance commitments + SIEM events ---
    ri = []
    for r in REGIONS:
        ri.append({"Region": r, "Purchased_Hours": round(random.uniform(9000, 14000), 0)})
    pd.DataFrame(ri).to_csv(REF / "ri_commitments.csv", index=False)
    siem = [{"Account": a, "Date": d.strftime("%Y-%m-%d"), "Events": int(np.random.poisson(3 + (sum(map(ord, a)) % 5)))}
            for a in ACCOUNTS for d in pd.date_range("2026-03-01", "2026-03-31")]
    pd.DataFrame(siem).to_csv(RAW / "siem_events_raw.csv", index=False)
    return raw


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    fx = build_reference()
    raw = build_raw(fx)
    print("raw usage rows:", raw.shape)
    print(raw.head(3).to_string())
