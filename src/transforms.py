"""Data TRANSFORMATION scenarios T1-T20 (T14 benchmark and T18 multi-cloud are documented as future work)."""
import hashlib
import numpy as np, pandas as pd

HOURS = lambda s: s / 3600


def t01_cubes(c):
    c = c.assign(Date=c["TS_UTC"].dt.date, Month=c["TS_UTC"].dt.strftime("%Y-%m"))
    agg = dict(total_cost=("Cost_INR", "sum"), total_hours=("Usage_seconds", lambda s: s.sum() / 3600), rows=("Usage_ID", "count"))
    return (c.groupby(["Date", "Service", "SKU", "Region"], as_index=False).agg(**agg),
            c.groupby(["Month", "Service", "SKU", "Region"], as_index=False).agg(**agg))

def t02_chargeback(c):
    return (c.groupby(["Dept", "Project"], as_index=False)["Cost_INR"].sum()
             .assign(Share_pct=lambda d: (100 * d["Cost_INR"] / d["Cost_INR"].sum()).round(2))
             .sort_values("Cost_INR", ascending=False))

def t03_ri(c, commit):
    hrs = c.assign(h=HOURS(c["Usage_seconds"]))
    reserved = hrs[hrs["Purchase_Option"] == "reserved"].groupby("Region")["h"].sum()
    total = hrs.groupby("Region")["h"].sum()
    out = commit.set_index("Region").assign(Reserved_Used_Hours=reserved, Total_Hours=total)
    out["Utilization_pct"] = (100 * out["Reserved_Used_Hours"] / out["Purchased_Hours"]).round(1)
    out["Coverage_pct"] = (100 * out["Reserved_Used_Hours"] / out["Total_Hours"]).round(1)
    return out.reset_index()

SMALLER = {"VM-STD-8": "VM-STD-4"}
def t04_rightsizing(inv, c):
    cost = c.groupby("Resource_ID")["Cost_INR"].sum()
    inv = inv.assign(Cost_INR=inv["Resource_ID"].map(cost).fillna(0))
    rec = inv[(inv["SKU"].isin(SMALLER)) & (inv["Peak_CPU_7d"] < 50)].copy()
    rec["Recommended_SKU"] = rec["SKU"].map(SMALLER); rec["Est_Saving_INR"] = (rec["Cost_INR"] * 0.5).round(2)
    return rec[["Resource_ID", "SKU", "Recommended_SKU", "Avg_CPU_7d", "Peak_CPU_7d", "Est_Saving_INR"]]

def t05_sre(inc, days=31, slo=99.0):   # internal SLO target (change to 99.9 for stricter)
    inc = inc.assign(down_min=(inc["Resolved"] - inc["Opened"]).dt.total_seconds() / 60)
    g = inc.groupby("Service")["down_min"].sum().rename("Downtime_min").reset_index()
    total = days * 24 * 60
    g["Uptime_pct"] = (100 * (1 - g["Downtime_min"] / total)).round(4)
    g["Allowed_downtime_min"] = round(total * (100 - slo) / 100, 1)
    g["Error_budget_left_min"] = (g["Allowed_downtime_min"] - g["Downtime_min"]).round(1)
    g["SLO_met"] = g["Uptime_pct"] >= slo
    return g

def t06_mtta_mttr(inc):
    d = inc.assign(Week=inc["Opened"].dt.tz_localize(None).dt.to_period("W").astype(str),
                   mtta=(inc["Acked"] - inc["Opened"]).dt.total_seconds() / 60,
                   mttr=(inc["Resolved"] - inc["Opened"]).dt.total_seconds() / 60)
    return d.groupby("Week", as_index=False).agg(Incidents=("Incident_ID", "count"), MTTA_min=("mtta", "mean"), MTTR_min=("mttr", "mean")).round(1)

def t07_anomaly_features(c):
    d = c.assign(Date=pd.to_datetime(c["TS_UTC"].dt.date)).groupby("Date")["Cost_INR"].sum().to_frame("cost")
    d["roll_mean_7"] = d["cost"].rolling(7, min_periods=3).mean().shift(1)
    d["roll_std_7"] = d["cost"].rolling(7, min_periods=3).std().shift(1)
    d["dod_change_pct"] = (d["cost"].pct_change() * 100).round(1)
    d["zscore"] = ((d["cost"] - d["roll_mean_7"]) / d["roll_std_7"]).round(2)
    d["flag"] = d["zscore"].abs() > 2
    return d.reset_index()

def t08_unit_cost(c, cat):
    v = c.merge(cat[["SKU", "vCPU"]], on="SKU"); comp = v[v["vCPU"] > 0]
    vh = HOURS(comp["Usage_seconds"]) * comp["vCPU"]
    per_sku = comp.assign(vh=vh).groupby("SKU").apply(lambda g: g["Cost_INR"].sum() / g["vh"].sum(), include_groups=False)
    storage = c[c["Service"] == "Storage"]
    return pd.DataFrame({"Metric": ["INR per vCPU-hour (VM SKUs)", "INR per storage-hour (BLOB-HOT)"] + [f"INR per vCPU-hour {k}" for k in per_sku.index],
                         "Value": [round(comp["Cost_INR"].sum() / vh.sum(), 2),
                                   round(storage["Cost_INR"].sum() / HOURS(storage["Usage_seconds"]).sum(), 2)] + [round(x, 2) for x in per_sku]})

KWH_PER_VCPU_H, KWH_PER_STORAGE_H = 0.012, 0.004   # ASSUMED energy factors (document in report)
def t09_carbon(c, cat, ef):
    v = c.merge(cat[["SKU", "vCPU"]], on="SKU")
    v["kWh"] = np.where(v["vCPU"] > 0, HOURS(v["Usage_seconds"]) * v["vCPU"] * KWH_PER_VCPU_H, HOURS(v["Usage_seconds"]) * KWH_PER_STORAGE_H)
    v = v.merge(ef, on="Region"); v["kgCO2"] = v["kWh"] * v["kgCO2_per_kWh"]
    return v.groupby(["Region", "Service"], as_index=False)[["kWh", "kgCO2"]].sum().round(2)

def t10_forecast(c, horizon=30):
    """Linear trend + day-of-week seasonality (numpy only, no extra libs). Use statsmodels/Prophet for extension."""
    d = c.assign(Date=pd.to_datetime(c["TS_UTC"].dt.date)).groupby("Date")["Cost_INR"].sum()
    d = d.asfreq("D", fill_value=0)
    x = np.arange(len(d)); k, b = np.polyfit(x, d.values, 1)
    resid = d.values - (k * x + b)
    season = pd.Series(resid, index=d.index).groupby(d.index.dayofweek).mean()
    fx = np.arange(len(d), len(d) + horizon); fd = pd.date_range(d.index[-1] + pd.Timedelta(days=1), periods=horizon)
    fc = k * fx + b + fd.dayofweek.map(season).values
    hist = pd.DataFrame({"Date": d.index, "Cost_INR": d.values, "Type": "actual"})
    return pd.concat([hist, pd.DataFrame({"Date": fd, "Cost_INR": np.maximum(fc, 0).round(2), "Type": "forecast"})], ignore_index=True)

def t11_tag_scorecard(inv, master):
    inv = inv.merge(master[["Account", "Dept"]], on="Account", how="left")
    inv["has_owner"] = inv["Tag_Owner"] != ""; inv["has_env"] = inv["Tag_Environment"] != "unknown"; inv["has_project"] = inv["Tag_Project"] != ""
    g = inv.groupby("Dept")[["has_owner", "has_env", "has_project"]].mean().mul(100).round(1)
    g["Overall_pct"] = g.mean(axis=1).round(1)
    return g.reset_index()

def t12_finops(c):
    paid = c[(c["Charge_Type"] == "paid") & ~c["is_anomaly"] & ~c["is_missing_cost"]]   # exclude spikes/imputed rows
    hours = HOURS(c["Usage_seconds"]).sum()
    return pd.DataFrame({"KPI": ["Total billed cost (INR)", "Blended rate (INR/hour)", "Effective discount vs list (%)", "Free-tier rows", "Credit rows"],
                         "Value": [round(c["Cost_INR"].sum(), 2), round(c["Cost_INR"].sum() / hours, 2),
                                   round(100 * (1 - paid["Cost_INR"].sum() / paid["List_Cost_INR"].sum()), 2),
                                   int((c["Charge_Type"] == "free_tier").sum()), int((c["Charge_Type"] == "credit").sum())]})

def t13_backlog(inv, rightsize, c):
    cost = c.groupby("Resource_ID")["Cost_INR"].sum()
    idle = inv[inv["is_idle"]].assign(Type="idle", Est_Saving_INR=lambda d: d["Resource_ID"].map(cost).fillna(0).round(2))
    idle = idle[["Resource_ID", "Type", "Est_Saving_INR"]]
    rs = rightsize.assign(Type="rightsize")[["Resource_ID", "Type", "Est_Saving_INR"]]
    out = pd.concat([idle, rs]).sort_values("Est_Saving_INR", ascending=False).reset_index(drop=True)
    out["Status"] = "open"
    return out

def t15_ticket_topics(t, k=4):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans
    X = TfidfVectorizer(stop_words="english").fit_transform(t["Text"].str.replace(r"\[.*?\]", "", regex=True))
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    t = t.assign(Cluster=km.labels_)
    terms = TfidfVectorizer(stop_words="english").fit(t["Text"].str.replace(r"\[.*?\]", "", regex=True)).get_feature_names_out()
    top = {i: ", ".join(terms[j] for j in km.cluster_centers_[i].argsort()[::-1][:4]) if len(terms) == km.cluster_centers_.shape[1] else "" for i in range(k)}
    out = t.groupby("Cluster").agg(Tickets=("Ticket_ID", "count"), Deflection_pct=("Self_Help_Solved", lambda s: round(100 * s.mean(), 1))).reset_index()
    out["Top_terms"] = out["Cluster"].map(top)
    return out, t

def t16_churn(c):
    end = c["TS_UTC"].max(); mid = end - pd.Timedelta(days=15); start = mid - pd.Timedelta(days=15)
    last = c[c["TS_UTC"] > mid].groupby("Account")["Usage_seconds"].sum()
    prev = c[(c["TS_UTC"] <= mid) & (c["TS_UTC"] > start)].groupby("Account")["Usage_seconds"].sum()
    d = pd.DataFrame({"prev": prev, "last": last}).fillna(0)
    d["Usage_change_pct"] = (100 * (d["last"] - d["prev"]) / d["prev"].replace(0, np.nan)).round(1)
    d["Risk"] = pd.cut(d["Usage_change_pct"], [-np.inf, -50, -20, np.inf], labels=["high", "medium", "low"])
    return d.reset_index().sort_values("Usage_change_pct")

COST_TO_SERVE_RATIO = 0.72   # ASSUMED proxy (document in report)
def t17_unit_economics(c):
    g = c.groupby("Service", as_index=False)["Cost_INR"].sum().rename(columns={"Cost_INR": "Revenue_INR"})
    g["Cost_to_serve_INR"] = (g["Revenue_INR"] * COST_TO_SERVE_RATIO).round(2)
    g["Gross_margin_pct"] = (100 * (g["Revenue_INR"] - g["Cost_to_serve_INR"]) / g["Revenue_INR"]).round(1)
    return g

def t19_security_cost(c, siem):
    d = c.assign(Date=c["TS_UTC"].dt.strftime("%Y-%m-%d")).groupby(["Account", "Date"], as_index=False)["Cost_INR"].sum()
    s = siem.assign(Account=siem["Account"].str.upper()).merge(d, on=["Account", "Date"], how="inner")
    corr = s["Events"].corr(s["Cost_INR"])
    return s, round(float(corr), 4)

def t20_privacy_extract(c, k=5, salt="project-salt"):
    h = lambda a: hashlib.sha256((salt + a).encode()).hexdigest()[:10]
    d = c.assign(Account_hash=c["Account"].map(h), Date=c["TS_UTC"].dt.date)
    g = d.groupby(["Date", "Dept"], as_index=False).agg(Accounts=("Account_hash", "nunique"), Cost_INR=("Cost_INR", "sum"))
    return g[g["Accounts"] >= k].drop(columns="Accounts")   # k-anonymity: suppress small groups
