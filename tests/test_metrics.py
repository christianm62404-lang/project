import numpy as np
import pandas as pd
import pytest

from elecforecast import metrics as M


def test_point_metrics():
    y, p = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 6.0])
    assert M.rmse(y, p) == pytest.approx(np.sqrt(3.0))
    assert M.mae(y, p) == pytest.approx(1.0)
    assert M.nmae(y, p) == pytest.approx(0.5)


def test_interval_metrics():
    y = np.array([0.0, 5.0, 10.0])
    lo, hi = np.array([-1.0, 0.0, 0.0]), np.array([1.0, 4.0, 10.0])
    assert M.coverage(y, lo, hi) == pytest.approx(2 / 3)
    assert M.mean_width(lo, hi) == pytest.approx((2 + 4 + 10) / 3)
    # second point misses by 1 -> penalty 2/0.1 * 1 = 20
    assert M.interval_score(y, lo, hi, 0.1) == pytest.approx((2 + 4 + 10 + 20) / 3)


def test_backtest_summary_is_mean_and_std_over_folds():
    rows = []
    for fold, err in [("a", 1.0), ("b", 3.0)]:
        for client in ["c1", "c2"]:
            rows.append(pd.DataFrame({"model": "m", "interval": "none", "client": client,
                                      "fold": fold, "y": [0.0, 0.0], "pred": [err, err],
                                      "lo": np.nan, "hi": np.nan}))
    s = M.summarize_backtest(pd.concat(rows), 0.1)
    assert s["cv_mae_mean"].iloc[0] == pytest.approx(2.0)
    assert s["cv_mae_std"].iloc[0] == pytest.approx(np.std([1.0, 3.0], ddof=1))
