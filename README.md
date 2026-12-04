# Day-Ahead Hourly Electricity Demand Forecasting with 90% Prediction Intervals

CAI 4105 course project, Christian Artigas.

This project forecasts each client's hourly electricity use for the next day and puts a 90% prediction interval around every forecast. It compares four point forecasters:

- a same-hour-last-week baseline
- a same-hour-yesterday rule
- ridge regression
- a random forest

Each forecaster is wrapped in **split conformal** or **CQR** (conformalized quantile regression) intervals.

## Data

[UCI ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321): 370 Portuguese clients, with a reading every 15 minutes from 2011 to 2014. The code downloads it automatically. It then:

- averages the readings to hourly values
- repairs the daylight-saving days
- keeps 2012–2014
- picks 50 clients spread from the smallest to the largest

All features use only data from at least 24 hours before the hour being forecast. A unit test checks this.

## Evaluation

- **Test set:** October–December 2014, used once at the end.
- **Choosing settings:** a 6-fold rolling backtest that forecasts each month from April to September 2014. Each fold trains on all earlier data, calibrates on the month before, and forecasts one month.
- **Metrics:**
  - point forecasts: RMSE, MAE, and normalized MAE (MAE divided by the client's mean load)
  - intervals: coverage and width
  - backtest numbers are the mean ± standard deviation over the 6 folds

## How to reproduce the main table

Requires Python 3.9 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest                  # unit tests
python -m elecforecast prepare    # download and clean the data
python -m elecforecast tune       # choose settings on the backtest
python -m elecforecast backtest   # backtest with the chosen settings
python -m elecforecast test       # held-out test set (runs once)
python -m elecforecast report     # writes results/main_table.md and figures
```

`python -m elecforecast all` runs `tune`, `backtest`, `test` and `report` in one go. The full run takes about 1.5 hours on a laptop. The random seed is fixed, so every run gives the same table.

## Results

| Method | Test nMAE | Test coverage | Test width (% of load) |
|---|---|---|---|
| Same hour last week (baseline) | 0.123 | 0.888 | 62.3 |
| Same hour yesterday | 0.128 | 0.889 | 61.5 |
| Ridge + CQR | 0.103 | 0.873 | 51.3 |
| Random forest + CQR | **0.096** | **0.888** | **41.1** |

For the two naive rules, the intervals come from split conformal. The full table, with backtest mean ± standard deviation, is in `results/main_table.md`. The figures are in `results/figures/`.

## Code layout

```
src/elecforecast/
  data.py        download, cleaning, client selection
  features.py    lag, rolling and calendar features
  models.py      baselines, ridge, random forest, quantile regression forest
  conformal.py   split conformal and CQR
  backtest.py    rolling folds
  metrics.py     error and interval metrics
  plots.py       figures
  cli.py         command line
tests/           unit tests
```

## Use of AI tools

Claude Code (Anthropic) helped with research and helped debug the code in this repository. The project design follows my approved proposal, and all results come from running the code.
