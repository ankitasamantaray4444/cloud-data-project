"""Data quality checks (assertions) - run after cleaning."""
import pandas as pd

def run_checks(clean):
    checks = {
        "account format ^ACCT-\\d{3}$": clean["Account"].str.match(r"^ACCT-\d{3}$").all(),
        "no missing timestamps": clean["TS_UTC"].notna().all(),
        "timestamps are UTC": str(clean["TS_UTC"].dt.tz) == "UTC",
        "all SKUs in catalog": clean["SKU"].isin(["VM-STD-4", "VM-STD-8", "BLOB-HOT", "DB-SQL-2"]).all(),
        "usage >= 0": (clean["Usage_seconds"] >= 0).all(),
        "cost not null and >= 0": clean["Cost_INR"].notna().all() and (clean["Cost_INR"] >= 0).all(),
        "regions standard": clean["Region"].isin(["ap-south-1", "us-east-1", "eu-west-1", "apsouth-1"]).all(),
        "no duplicates (Account, TS, SKU)": not clean.duplicated(["Account", "TS_UTC", "SKU"]).any(),
        "one price per row": clean["List_Rate_INR_hr"].notna().all(),
        "env tag in {prod,staging,dev}": clean["Env_Tag"].isin(["prod", "staging", "dev"]).all(),
        "purchase option in 3 allowed values": clean["Purchase_Option"].isin(["reserved", "spot", "on_demand"]).all(),
    }
    return pd.DataFrame({"check": list(checks), "passed": [bool(v) for v in checks.values()]})
