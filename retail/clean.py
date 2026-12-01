"""Load and clean UCI Online Retail II, then build weekly demand per product.

Cleaning decisions (see notebooks/01_data.ipynb for why):
  - drop exact duplicate rows (34k of them)
  - keep only real products: StockCode is 5 digits + optional letters. This drops
    POST, DOT, M (manual), BANK CHARGES, AMAZONFEE, gift vouchers etc.
  - remove cancelled orders together with the order they cancel. A cancellation
    ("C" invoice) is matched to an earlier sale with the same customer, product
    and quantity; both are dropped. Unmatched cancellations are dropped as well,
    since we can't tell what they undo.
  - drop zero/negative prices and quantities
  - weeks run Monday-Sunday; the first and last week of the data are partial and dropped
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "online_retail_ii.csv.gz"
PRODUCT_CODE = r"^\d{5}[A-Za-z]{0,2}$"


def load_raw(path=RAW):
    df = pd.read_csv(path, parse_dates=["InvoiceDate"], dtype={"Invoice": str, "StockCode": str})
    return df.rename(columns={"Customer ID": "customer", "InvoiceDate": "ts", "StockCode": "sku",
                              "Quantity": "qty", "Price": "price", "Invoice": "invoice",
                              "Description": "description", "Country": "country"})


def remove_cancelled(df):
    """Drop each cancellation and one matching earlier sale (same customer, sku, qty)."""
    is_cancel = df["invoice"].str.startswith("C")
    sales = df[~is_cancel].copy()
    canc = df[is_cancel & df["customer"].notna()].copy()
    canc["qty"] = -canc["qty"]

    key = ["customer", "sku", "qty"]
    # pair the n-th cancellation of a key with the n-th most recent sale of that key
    sales = sales.sort_values("ts", ascending=False)
    sales["k"] = sales.groupby(key, dropna=False).cumcount()
    canc["k"] = canc.groupby(key).cumcount()
    matched = sales.merge(canc[key + ["k"]], on=key + ["k"], how="left", indicator=True)
    kept = matched[matched["_merge"] == "left_only"].drop(columns=["k", "_merge"])
    n_removed = (matched["_merge"] == "both").sum()
    return kept.sort_values("ts").reset_index(drop=True), int(n_removed)


def clean(df):
    report = {"raw_rows": len(df)}
    df = df.drop_duplicates()
    report["after_dedup"] = len(df)
    df = df[df["sku"].str.match(PRODUCT_CODE)]
    report["after_products_only"] = len(df)
    df, report["sales_cancelled"] = remove_cancelled(df)
    df = df[(df["qty"] > 0) & (df["price"] > 0)].copy()
    report["clean_rows"] = len(df)
    df["week"] = df["ts"].dt.to_period("W-SUN").dt.start_time
    first, last = df["week"].min(), df["week"].max()
    df = df[(df["week"] > first) & (df["week"] < last)]
    report["weeks"] = int(df["week"].nunique())
    return df, report


def flag_bulk(df, min_qty=100, pct=0.99):
    """A line is 'bulk' if it's above the product's 99th percentile line size and at least ``min_qty``.

    These are the occasional wholesale orders: about 0.5% of lines but a large share of units.
    Thresholds are computed on the first year only so the test period doesn't leak in.
    """
    first_year = df[df["week"] < df["week"].min() + pd.Timedelta(weeks=52)]
    q = first_year.groupby("sku")["qty"].quantile(pct)
    thr = np.maximum(df["sku"].map(q).fillna(min_qty), min_qty)
    return df["qty"] > thr


def weekly_demand(df, min_active_share=0.8):
    """Weekly units per sku, split into base and bulk demand, for regularly selling products."""
    df = df.assign(bulk=flag_bulk(df))
    df["base_qty"] = np.where(df["bulk"], 0, df["qty"])
    df["revenue"] = df["qty"] * df["price"]
    g = df.groupby(["sku", "week"])
    w = g.agg(units=("qty", "sum"), base_units=("base_qty", "sum"), revenue=("revenue", "sum"),
              customers=("customer", "nunique"), orders=("invoice", "nunique")).reset_index()
    w["avg_price"] = w["revenue"] / w["units"]

    weeks = pd.Index(sorted(df["week"].unique()), name="week")
    active = w.groupby("sku")["week"].nunique() / len(weeks)
    keep = active[active >= min_active_share].index
    full = pd.MultiIndex.from_product([keep, weeks], names=["sku", "week"])
    w = w.set_index(["sku", "week"]).reindex(full).reset_index()
    for c in ["units", "base_units", "revenue", "customers", "orders"]:
        w[c] = w[c].fillna(0)
    w["avg_price"] = w.groupby("sku")["avg_price"].ffill().bfill()
    w["bulk_units"] = w["units"] - w["base_units"]
    return w
