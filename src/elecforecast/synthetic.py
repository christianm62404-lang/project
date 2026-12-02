"""Synthetic stand-in for the raw UCI file, for smoke tests only.

Produces 15-minute data with the same layout and quirks as LD2011_2014.txt
(end-labelled timestamps, late starters with leading zeros, the two
daylight-saving artefacts) so the whole pipeline can be checked without the
download. Results on synthetic data mean nothing about the real question.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import last_sunday


def make_raw(n_clients: int = 12, seed: int = 0, start="2011-01-01", end="2015-01-01"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(pd.Timestamp(start) + pd.Timedelta("15min"), end, freq="15min")
    t = (idx - idx[0]).total_seconds().to_numpy() / 3600.0  # hours
    hour = (idx.hour + idx.minute / 60).to_numpy()
    dow = idx.dayofweek.to_numpy()
    doy = idx.dayofyear.to_numpy()
    cols = {}
    for c in range(n_clients):
        scale = float(np.exp(rng.uniform(np.log(5), np.log(2000))))
        daily = 1 + 0.6 * np.exp(-((hour - rng.uniform(10, 20)) ** 2) / 18)
        weekly = np.where(dow >= 5, rng.uniform(0.5, 1.1), 1.0)
        yearly = 1 + 0.2 * np.cos(2 * np.pi * (doy - rng.uniform(0, 60)) / 365.25)
        trend = 1 + rng.normal(0, 0.05) * t / t[-1]
        # AR(1) noise at the daily level plus white noise.
        n_days = int(np.ceil(len(idx) / 96)) + 1
        ar = np.zeros(n_days)
        for d in range(1, n_days):
            ar[d] = 0.8 * ar[d - 1] + rng.normal(0, 0.05)
        day_noise = ar[np.arange(len(idx)) // 96]
        v = scale * daily * weekly * yearly * trend * (1 + day_noise)
        v *= 1 + rng.normal(0, 0.05 + 0.1 * rng.random(), len(idx))
        v = np.maximum(v, 0)
        if c % 5 == 4:  # a late starter
            v[idx < pd.Timestamp("2011-06-01")] = 0
        if c == n_clients - 1 and n_clients > 3:  # a client that stops
            v[idx >= pd.Timestamp("2014-06-01")] = 0
        cols[f"MT_{c + 1:03d}"] = v.astype("float32")
    df = pd.DataFrame(cols, index=idx)
    df.index.name = "time"
    # Daylight-saving artefacts, as in the real file.
    for year in range(idx[0].year, idx[-1].year + 1):
        day = last_sunday(year, 3)
        m = (df.index > day + pd.Timedelta("1h")) & (df.index <= day + pd.Timedelta("2h"))
        df.loc[m] = 0.0
        day = last_sunday(year, 10)
        m = (df.index > day + pd.Timedelta("1h")) & (df.index <= day + pd.Timedelta("2h"))
        df.loc[m] = df.loc[m] * 2.0
    return df
