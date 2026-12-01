import numpy as np
import pandas as pd
import pytest

from retail.clean import remove_cancelled
from retail.forecast import FEATURES, make_frame, wape


def _lines(rows):
    return pd.DataFrame(rows, columns=["invoice", "sku", "qty", "ts", "customer", "price"]).assign(
        ts=lambda d: pd.to_datetime(d["ts"]))


def test_cancellation_removes_the_matching_order_only():
    df = _lines([
        ("1", "A", 10, "2011-01-01", 1.0, 2.0),
        ("2", "A", 80000, "2011-01-02", 1.0, 2.0),   # phantom order
        ("C3", "A", -80000, "2011-01-02", 1.0, 2.0),  # its cancellation
        ("4", "A", 10, "2011-01-03", 2.0, 2.0),
    ])
    kept, n = remove_cancelled(df)
    assert n == 1
    assert sorted(kept["qty"].tolist()) == [10, 10]


def test_cancellation_needs_same_customer():
    df = _lines([
        ("1", "A", 5, "2011-01-01", 1.0, 2.0),
        ("C2", "A", -5, "2011-01-02", 2.0, 2.0),
    ])
    kept, n = remove_cancelled(df)
    assert n == 0 and len(kept) == 1


def _toy_weekly(seed=0, weeks=80):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([["A", "B"], pd.date_range("2010-01-04", periods=weeks, freq="7D")], names=["sku", "week"])
    w = pd.DataFrame(index=idx).reset_index()
    w["units"] = rng.poisson(20, len(w)).astype(float)
    w["base_units"] = w["units"]
    w["bulk_units"] = 0.0
    w["customers"] = rng.poisson(3, len(w)).astype(float)
    w["avg_price"] = 2.0
    return w


def test_features_only_use_data_up_to_the_origin():
    w = _toy_weekly()
    origin = w["week"].unique()[60]
    tampered = w.copy()
    tampered.loc[tampered["week"] > origin, ["units", "base_units", "customers"]] = 99999
    a = make_frame(w)
    b = make_frame(tampered)
    sel = lambda f: f[f["origin"] == origin].sort_values(["sku", "h"])[FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(sel(a), sel(b))


def test_wape():
    assert wape([10, 0, 10], [8, 1, 12]) == pytest.approx(0.25)
