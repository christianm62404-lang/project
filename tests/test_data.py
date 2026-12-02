import numpy as np
import pandas as pd

from elecforecast import data


def test_last_sunday():
    assert data.last_sunday(2014, 3) == pd.Timestamp("2014-03-30")
    assert data.last_sunday(2014, 10) == pd.Timestamp("2014-10-26")
    assert data.last_sunday(2012, 3) == pd.Timestamp("2012-03-25")


def test_to_hourly_uses_end_labelled_readings():
    idx = pd.date_range("2013-01-01 00:15", periods=8, freq="15min")
    df = pd.DataFrame({"MT_001": [1, 1, 1, 1, 3, 3, 3, 3]}, index=idx, dtype="float32")
    h = data.to_hourly(df)
    assert list(h.index) == [pd.Timestamp("2013-01-01 00:00"), pd.Timestamp("2013-01-01 01:00")]
    assert list(h["MT_001"]) == [1.0, 3.0]


def test_fix_dst_march_and_october():
    idx = pd.date_range("2014-03-28", "2014-11-01", freq="15min")
    df = pd.DataFrame({"a": 10.0, "b": 20.0}, index=idx)
    mar = data.last_sunday(2014, 3)
    oct_ = data.last_sunday(2014, 10)
    m = (idx > mar + pd.Timedelta("1h")) & (idx <= mar + pd.Timedelta("2h"))
    o = (idx > oct_ + pd.Timedelta("1h")) & (idx <= oct_ + pd.Timedelta("2h"))
    df.loc[m] = 0.0
    df.loc[o] *= 2
    fixed = data.fix_dst(df)
    np.testing.assert_allclose(fixed["a"].to_numpy(), 10.0)
    np.testing.assert_allclose(fixed["b"].to_numpy(), 20.0)


def test_trim_leading_zeros():
    df = pd.DataFrame({"a": [0.0, 0.0, 1.0, 0.0, 2.0]})
    out = data.trim_leading_zeros(df)
    assert out["a"].isna().tolist() == [True, True, False, False, False]
    assert out["a"].iloc[3] == 0.0


def test_select_clients_spans_sizes():
    s = pd.DataFrame({"eligible": True, "mean_kw": np.arange(1, 101, dtype=float)},
                     index=[f"MT_{i:03d}" for i in range(100)])
    chosen = data.select_clients(s, 5)
    assert len(chosen) == 5
    assert chosen[0] == "MT_000" and chosen[-1] == "MT_099"
