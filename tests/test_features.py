"""Leakage tests: no feature for hour t may depend on load later than t - 24 h."""

import numpy as np
import pandas as pd
import pytest

from elecforecast import features as F


@pytest.fixture
def series():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2013-01-01", periods=24 * 60, freq="h")
    return pd.Series(rng.gamma(2.0, 50.0, len(idx)), index=idx)


def test_features_ignore_values_after_forecast_time(series):
    """Perturb every value later than t - 24 h; features at t must not change."""
    base = F.build_features(series, dropna=False)
    feat_cols = [c for c in base.columns if c != "y"]
    rng = np.random.default_rng(1)
    for pos in rng.choice(np.arange(400, len(series)), size=25, replace=False):
        t = series.index[pos]
        perturbed = series.copy()
        perturbed[series.index > t - pd.Timedelta(hours=F.MIN_LAG)] += 1e4
        f2 = F.build_features(perturbed, dropna=False)
        pd.testing.assert_series_equal(base.loc[t, feat_cols], f2.loc[t, feat_cols])


def test_features_do_use_the_newest_allowed_value(series):
    """The value at exactly t - 24 h is allowed, and the lag-24 feature uses it."""
    t = series.index[500]
    s2 = series.copy()
    s2[t - pd.Timedelta(hours=24)] += 1e4
    f1 = F.build_features(series, dropna=False)
    f2 = F.build_features(s2, dropna=False)
    assert f2.loc[t, "lag_24"] - f1.loc[t, "lag_24"] == pytest.approx(1e4)


def test_lag_values_match_timestamps(series):
    f = F.build_features(series)
    for k in F.LAGS:
        src = series.reindex(f.index - pd.Timedelta(hours=k)).to_numpy()
        np.testing.assert_allclose(f[f"lag_{k}"].to_numpy(), src)


def test_target_is_not_a_feature():
    assert "y" not in F.TREE_FEATURES
    assert "y" not in F.LINEAR_NUMERIC + F.LINEAR_CATEGORICAL


def test_portuguese_holidays_present():
    idx = pd.date_range("2013-12-25", periods=24, freq="h")
    cal = F.calendar_features(idx)
    assert cal["is_holiday"].all() and cal["is_offday"].all()
