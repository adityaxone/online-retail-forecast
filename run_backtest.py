"""Rebuild the weekly data and run the backtest.

    python run_backtest.py
"""
from retail.clean import clean, load_raw, weekly_demand, DATA
from retail.forecast import backtest

if __name__ == "__main__":
    df, report = clean(load_raw())
    print(report)
    weekly = weekly_demand(df)
    weekly.to_csv(DATA / "weekly.csv.gz", index=False)
    results = backtest(weekly)
    results.to_csv("results/backtest.csv.gz", index=False)
    print(f"{results['sku'].nunique()} products, {results['fold'].nunique()} folds, {len(results)} forecasts")
