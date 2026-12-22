"""Run: python tests/test_sample_row.py  -> the sir's sample row must become the expected cleaned row."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import pandas as pd, clean_rules as cr
ROOT = Path(__file__).parents[1]
raw = pd.DataFrame([{"Usage_ID": "U6001", "Account": "acct-009", "TS": "2026/03/10 25:05", "Service": "Compute", "SKU": "VMstd_4",
                     "Usage": "12,000", "Unit": "sec", "Cost": "Rs. 1,200.50", "Region": "apsouth 1", "Ticket_ID": "t-77",
                     "Resource_ID": "res-aji0y6dp", "Env_Tag": "prod", "Purchase_Option": "RI", "Note": ""}])
ref = {"master": pd.read_csv(ROOT / "data/reference/account_master.csv"), "catalog": pd.read_csv(ROOT / "data/reference/sku_catalog.csv"),
       "price": pd.read_csv(ROOT / "data/reference/price_list.csv"), "region_map": pd.read_csv(ROOT / "data/reference/region_map.csv"),
       "fx": pd.read_csv(ROOT / "data/reference/fx_rates.csv"), "inventory": pd.read_csv(ROOT / "data/reference/resource_inventory.csv", dtype=str)}
c, _ = cr.clean_usage(raw, ref); r = c.iloc[0]
exp = {"Usage_ID": "U6001", "Account": "ACCT-009", "TS_UTC": pd.Timestamp("2026-03-10 01:05:00", tz="UTC"), "Service": "Compute",
       "SKU": "VM-STD-4", "Usage_seconds": 12000, "Cost_INR": 1200.5, "Region": "apsouth-1", "Ticket_ID": "T-77"}
for k, v in exp.items():
    assert r[k] == v, f"{k}: got {r[k]!r}, expected {v!r}"
print("PASS - sample row matches the Expected Cleaned Dataset:\n", c[list(exp)].to_string(index=False))
