"""Weekly product forecasts 1-4 weeks ahead, and a rolling-origin backtest.

Every forecast is made from an origin week ``o`` for target week ``o + h`` (h = 1..4),
using only data up to and including week ``o``. Training rows are built the same way,
so one global model covers all products and all four horizons.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZONS = (1, 2, 3, 4)
LAGS = (1, 2, 3, 4, 6, 8, 13)


def make_frame(w, target="units"):
    """One row per (sku, target week, horizon) with features known at the origin."""
    w = w.sort_values(["sku", "week"]).reset_index(drop=True)
    g = w.groupby("sku", sort=False)
    sku_mean = g[target].transform(lambda s: s.shift(1).expanding().mean())  # history-only level
    frames = []
    for h in HORIZONS:
        f = pd.DataFrame({"sku": w["sku"], "week": w["week"], "h": h, "y": w[target],
                          "units": w["units"], "base_units": w["base_units"]})
        for k in LAGS:
            f[f"lag_{k}"] = g[target].shift(h + k - 1)
        origin = g[target].shift(h)  # value at the origin week
        f["ma_4"] = origin.groupby(w["sku"]).transform(lambda s: s.rolling(4, min_periods=2).mean())
        f["ma_13"] = origin.groupby(w["sku"]).transform(lambda s: s.rolling(13, min_periods=4).mean())
        f["ma_26"] = origin.groupby(w["sku"]).transform(lambda s: s.rolling(26, min_periods=8).mean())
        f["sd_13"] = origin.groupby(w["sku"]).transform(lambda s: s.rolling(13, min_periods=4).std())
        f["zero_share_13"] = origin.groupby(w["sku"]).transform(lambda s: (s == 0).rolling(13, min_periods=4).mean())
        f["customers_4"] = g["customers"].shift(h).groupby(w["sku"]).transform(lambda s: s.rolling(4, min_periods=2).mean())
        f["bulk_26"] = g["bulk_units"].shift(h).groupby(w["sku"]).transform(lambda s: s.rolling(26, min_periods=8).mean())
        f["price"] = g["avg_price"].shift(h)
        f["price_change"] = f["price"] / g["avg_price"].shift(h + 12) - 1
        f["last_year"] = g[target].shift(52)  # same week last year (always known: 52 > 4)
        f["last_year_ma_4"] = g[target].shift(50).groupby(w["sku"]).transform(lambda s: s.rolling(5, min_periods=3).mean())
        f["sku_level"] = sku_mean.groupby(w["sku"]).shift(h - 1)
        f["weekofyear"] = w["week"].dt.isocalendar().week.astype(int).to_numpy()
        f["origin"] = w["week"] - pd.to_timedelta(7 * h, unit="D")
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


FEATURES = [f"lag_{k}" for k in LAGS] + [
    "ma_4", "ma_13", "ma_26", "sd_13", "zero_share_13", "customers_4", "bulk_26",
    "price", "price_change", "last_year", "last_year_ma_4", "sku_level", "weekofyear", "h",
]


def gbm(seed=0):
    return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=400,
                                         max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0,
                                         random_state=seed)


def wape(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.abs(y - f).sum() / y.sum())


def bias(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float((f - y).sum() / y.sum())


def backtest(w, n_folds=6, step=4, min_train_weeks=30):
    """Rolling origins every ``step`` weeks over the end of the data.

    Returns one row per (sku, target week, horizon) in the test windows, with
    forecasts from each method for total units.
    """
    total = make_frame(w, "units")
    base = make_frame(w, "base_units")
    weeks = np.sort(w["week"].unique())
    origins = [weeks[-1 - 4 - step * k] for k in range(n_folds - 1, -1, -1)]

    out = []
    for fold, o in enumerate(origins, 1):
        o = pd.Timestamp(o)
        test_mask = (total["origin"] == o)
        # training rows: target already observed at the origin
        train_mask = (total["week"] <= o) & (total["week"] >= weeks[0] + pd.Timedelta(weeks=min_train_weeks))
        tr, te = total[train_mask], total[test_mask].copy()
        btr, bte = base[train_mask], base[test_mask]

        te["naive"] = te["lag_1"]
        te["ma_4_fc"] = te["ma_4"]
        te["ma_13_fc"] = te["ma_13"]
        te["gbm_total"] = gbm().fit(tr[FEATURES], tr["y"]).predict(te[FEATURES])
        # base demand model + the recent average of bulk units
        te["gbm_base"] = gbm().fit(btr[FEATURES], btr["y"]).predict(bte[FEATURES])
        te["gbm_split"] = te["gbm_base"] + te["bulk_26"].fillna(0)
        # the same baselines computed on the base series, for a fair base-demand comparison
        te["ma_4_base"] = bte["ma_4"].to_numpy()
        te["ma_13_base"] = bte["ma_13"].to_numpy()
        te["fold"] = fold
        out.append(te)
    return pd.concat(out, ignore_index=True)


METHODS = {
    "naive": "Last week",
    "ma_4_fc": "4-week average",
    "ma_13_fc": "13-week average",
    "gbm_total": "GBM on total units",
    "gbm_split": "GBM on base units + avg bulk",
}


def paired_wape_diff(df, actual, a, b, by="sku", n_boot=1000, seed=0):
    """WAPE(a) - WAPE(b) with a bootstrap over products (whole series resampled together)."""
    g = df.groupby(by)
    abs_a = g.apply(lambda d: np.abs(d[actual] - d[a]).sum()).to_numpy()
    abs_b = g.apply(lambda d: np.abs(d[actual] - d[b]).sum()).to_numpy()
    vol = g[actual].sum().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vol), (n_boot, len(vol)))
    diffs = (abs_a[idx].sum(1) - abs_b[idx].sum(1)) / vol[idx].sum(1)
    est = (abs_a.sum() - abs_b.sum()) / vol.sum()
    return float(est), *np.percentile(diffs, [2.5, 97.5])
