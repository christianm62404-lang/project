"""Day-ahead features built only from information available at forecast time.

The forecast for every hour of day D is issued at midnight at the start of D.
Every load-based feature for target hour ``t`` therefore uses values at
``t - 24`` hours or earlier (``MIN_LAG``). Calendar features (hour, weekday,
month, public holiday) are known in advance and are not leakage.

``tests/test_features.py`` checks this: changing any load value later than
``t - 24`` must leave every feature at ``t`` unchanged.
"""

from __future__ import annotations

from functools import lru_cache

import holidays as holidays_lib
import numpy as np
import pandas as pd

MIN_LAG = 24  # hours between the newest value a feature may use and the target

LAGS = (24, 48, 72, 168, 336)

LOAD_FEATURES = [f"lag_{k}" for k in LAGS] + [
    "same_hour_mean_7d",
    "roll_mean_24",
    "roll_std_24",
    "roll_min_24",
    "roll_max_24",
    "roll_mean_168",
]
CALENDAR_NUMERIC = [
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_holiday",
    "is_offday",
]
# Categorical columns for the linear model (one-hot encoded there).
CATEGORICAL = ["hour", "dow", "month", "hour_offday"]

# Columns used by tree models (they split on raw integer codes).
TREE_FEATURES = LOAD_FEATURES + CALENDAR_NUMERIC + ["hour", "dow", "month"]
# Columns used by the linear model.
LINEAR_NUMERIC = LOAD_FEATURES + CALENDAR_NUMERIC
LINEAR_CATEGORICAL = CATEGORICAL


@lru_cache(maxsize=None)
def portugal_holidays(years: tuple[int, ...]) -> frozenset:
    """Portuguese national public holidays (fixed before tuning)."""
    return frozenset(holidays_lib.Portugal(years=list(years)).keys())


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    f = pd.DataFrame(index=index)
    hour = index.hour
    dow = index.dayofweek
    doy = index.dayofyear
    f["hour"] = hour
    f["dow"] = dow
    f["month"] = index.month
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    hol = portugal_holidays(tuple(sorted(set(index.year))))
    is_hol = np.array([d in hol for d in index.date])
    f["is_weekend"] = (dow >= 5).astype(int)
    f["is_holiday"] = is_hol.astype(int)
    f["is_offday"] = ((dow >= 5) | is_hol).astype(int)
    f["hour_offday"] = hour + 24 * f["is_offday"]
    return f


def load_features(y: pd.Series) -> pd.DataFrame:
    """Lag and rolling features, all shifted by at least ``MIN_LAG`` hours.

    ``y`` must be on a regular hourly index so that ``shift(k)`` means k hours.
    """
    if y.index.freq is None or pd.Timedelta(y.index.freq) != pd.Timedelta("1h"):
        y = y.asfreq("h")
    f = pd.DataFrame(index=y.index)
    for k in LAGS:
        f[f"lag_{k}"] = y.shift(k)
    f["same_hour_mean_7d"] = sum(y.shift(24 * d) for d in range(1, 8)) / 7.0
    past = y.shift(MIN_LAG)  # newest usable value
    r24 = past.rolling(24, min_periods=24)
    f["roll_mean_24"] = r24.mean()
    f["roll_std_24"] = r24.std()
    f["roll_min_24"] = r24.min()
    f["roll_max_24"] = r24.max()
    f["roll_mean_168"] = past.rolling(168, min_periods=168).mean()
    return f


def build_features(y: pd.Series, dropna: bool = True) -> pd.DataFrame:
    """Target ``y`` plus every feature, one row per target hour."""
    y = y.asfreq("h").astype("float64")
    f = pd.concat([load_features(y), calendar_features(y.index)], axis=1)
    f.insert(0, "y", y)
    if dropna:
        f = f.dropna()
    return f
