# Main results

Backtest: mean ± std over 6 monthly folds (2014-04 to 2014-09) of the across-client average. Test: Oct-Dec 2014, single score.

## Point forecasts

| Method | CV RMSE (kW) | CV MAE (kW) | CV nMAE | Test RMSE | Test MAE | Test nMAE |
|---|---|---|---|---|---|---|
| Same hour last week | 318.11 ± 93.49 | 202.38 ± 55.26 | 0.138 ± 0.012 | 262.36 | 152.05 | 0.123 |
| Same hour yesterday | 182.53 ± 38.87 | 118.27 ± 25.78 | 0.123 ± 0.011 | 179.66 | 109.01 | 0.128 |
| Ridge | 168.22 ± 38.48 | 120.89 ± 30.56 | 0.103 ± 0.007 | 155.03 | 99.18 | 0.103 |
| Random forest | 166.72 ± 36.87 | 108.89 ± 24.53 | 0.098 ± 0.008 | 150.05 | 89.89 | 0.096 |

## 90% prediction intervals

| Method | CV coverage | CV width (kW) | CV width (% of mean) | CV interval score | Test coverage | Test width (kW) | Test width (%) | Test interval score |
|---|---|---|---|---|---|---|---|---|
| Ridge + in-sample residuals | 0.885 ± 0.020 | 481.1 ± 6.2 | 43.9 ± 3.1 | 833.0 ± 208.0 | 0.895 | 497.2 | 46.8 | 773.0 |
| Random forest + in-sample residuals | 0.829 ± 0.027 | 374.5 ± 4.7 | 34.1 ± 2.7 | 932.2 ± 286.2 | 0.844 | 388.9 | 36.5 | 781.9 |
| Same hour last week + split conformal | 0.877 ± 0.031 | 993.7 ± 410.9 | 64.8 ± 8.4 | 1662.1 ± 537.4 | 0.888 | 939.0 | 62.3 | 1329.3 |
| Same hour yesterday + split conformal | 0.892 ± 0.013 | 579.6 ± 155.5 | 60.9 ± 5.4 | 924.1 ± 168.9 | 0.889 | 561.7 | 61.5 | 910.8 |
| Ridge + split conformal | 0.884 ± 0.020 | 517.6 ± 159.4 | 44.4 ± 3.2 | 822.9 ± 159.1 | 0.880 | 504.7 | 43.3 | 783.0 |
| Random forest + split conformal | 0.881 ± 0.020 | 519.9 ± 184.2 | 43.2 ± 3.8 | 860.8 ± 162.5 | 0.883 | 504.8 | 42.5 | 774.8 |
| Ridge + CQR | 0.886 ± 0.016 | 558.5 ± 101.9 | 48.1 ± 5.7 | 751.6 ± 145.2 | 0.873 | 441.1 | 51.3 | 684.7 |
| Random forest + CQR | 0.900 ± 0.008 | 520.2 ± 89.7 | 42.0 ± 3.0 | 663.8 ± 122.7 | 0.888 | 372.7 | 41.1 | 556.3 |
