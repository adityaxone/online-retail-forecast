# Forecasting a wholesaler's weekly demand

Weekly unit forecasts, 1-4 weeks ahead, for 722 products of a UK online gift retailer, using the [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) transaction data (Dec 2009 - Dec 2011, about 1 million invoice lines).

Many of the customers are wholesalers, and that ends up being the main story: a small number of very large orders cause a big share of the forecast error, no matter what model you use.

## Findings

Rolling-origin backtest, 6 origins from June to November 2011, WAPE (lower is better):

| | Total units | Base units (bulk orders removed) | Bias on base units |
|---|---|---|---|
| Last week | 0.848 | | |
| 4-week average | 0.675 | 0.572 | -6.6% |
| 13-week average | 0.648 | 0.574 | -7.4% |
| Gradient boosting (global, Poisson loss) | 0.644 | 0.561 | 0.0% |

- On total units the model ties a 13-week moving average (difference -0.005, 95% CI -0.019 to +0.009, bootstrapped over products).
- Bulk orders, lines above a product's 99th percentile size, are 0.5% of order lines but 18% of units (16% within the forecast products). The 3% of product-weeks that contain one account for about 25% of the absolute error, for every method.
- On base demand the model is better by about 2% (CI excludes zero). Its main advantage is bias: the moving averages under-forecast by about 7% because they lag behind growth and the Christmas ramp-up, while the model is unbiased.

![WAPE and bias](figures/wape_and_bias.png)

![bulk example](figures/bulk_example.png)

## Cleaning

The raw file needs work before it's usable; the details are in `notebooks/01_data.ipynb`. In short:

- 34k exact duplicate rows
- non-product lines such as postage, manual adjustments, bank charges and Amazon fees
- cancelled orders: removing only the "C" lines leaves phantom orders behind. The largest line in the data (80,995 paper birdies) was cancelled 12 minutes after it was placed. Each cancellation is matched to the sale it reverses and both are dropped.
- no Saturday trading and a Christmas shutdown, so everything is weekly
- only products that sell in at least 80% of weeks are forecast (722 of ~4,900, covering 55% of units)

## Layout

```
retail/clean.py       cleaning, bulk-order flag, weekly demand table
retail/forecast.py    feature frame (forecast origin + horizon), baselines, GBM, backtest
run_backtest.py       rebuilds everything and writes results/backtest.csv.gz
download_data.py      fetches the UCI file and converts the Excel sheets to csv
notebooks/01_data.ipynb       what's wrong with the raw data and how it's fixed
notebooks/02_backtest.ipynb   results
tests/                cancellation matching, no-lookahead check on features
```

## Running

```
pip install -r requirements.txt
python download_data.py
python run_backtest.py     # about a minute
pytest
```
