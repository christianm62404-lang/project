"""Download, clean and resample the UCI ElectricityLoadDiagrams20112014 data.

Raw format (from the UCI page): one text file, ``;`` separated with ``,`` as
the decimal mark, first column a timestamp, then 370 columns ``MT_001`` to
``MT_370`` holding the average power in kW over each 15-minute interval. A
timestamp marks the *end* of its interval (00:15 covers 00:00-00:15).

Known quirks handled here:

* Clients that start recording late hold zeros before their first reading.
  Those leading zeros are set to missing.
* On the March daylight-saving day (23 hours) the readings from 1:00 to 2:00
  are zero for every client. They are set to missing and interpolated.
* On the October daylight-saving day (25 hours) the readings from 1:00 to
  2:00 add up two hours of consumption. They are halved.
"""

from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


# --- Download ---------------------------------------------------------------
def download_raw(data_dir: Path) -> Path:
    """Download and unzip the raw file if it is not already there."""
    raw_dir = Path(data_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    txt_path = raw_dir / config.RAW_FILENAME
    if txt_path.exists():
        return txt_path
    zip_path = raw_dir / "electricityloaddiagrams20112014.zip"
    if not zip_path.exists():
        print(f"Downloading {config.RAW_URL} ...")
        urllib.request.urlretrieve(config.RAW_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extract(config.RAW_FILENAME, raw_dir)
    return txt_path


def read_raw(path: Path) -> pd.DataFrame:
    """Read the 15-minute raw file into a float32 DataFrame indexed by time."""
    header = pd.read_csv(path, sep=";", nrows=0, index_col=0)
    dtypes = {c: "float32" for c in header.columns}
    df = pd.read_csv(
        path, sep=";", decimal=",", index_col=0, parse_dates=True, dtype=dtypes
    )
    df.index.name = "time"
    return df.sort_index()


# --- Cleaning ---------------------------------------------------------------
def last_sunday(year: int, month: int) -> pd.Timestamp:
    """Last Sunday of a month (EU daylight-saving change days)."""
    last_day = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return last_day - pd.Timedelta(days=(last_day.dayofweek + 1) % 7)


def fix_dst(df15: pd.DataFrame) -> pd.DataFrame:
    """Repair the two daylight-saving artefacts in 15-minute data."""
    df = df15.copy()
    for year in sorted(set(df.index.year)):
        # March: readings in (01:00, 02:00] are zero for every client.
        day = last_sunday(year, 3)
        window = df.loc[day + pd.Timedelta("15min") : day + pd.Timedelta("3h")]
        if len(window):
            prev = df.reindex(window.index - pd.Timedelta("1D"))
            active_prev = (prev.to_numpy() > 0).sum(axis=1)
            active_now = (window.to_numpy() > 0).sum(axis=1)
            dead = window.index[(active_prev > 0) & (active_now <= 0.01 * active_prev)]
            df.loc[dead] = np.nan
        # October: readings in (01:00, 02:00] hold two hours of consumption.
        day = last_sunday(year, 10)
        mask = (df.index > day + pd.Timedelta("1h")) & (
            df.index <= day + pd.Timedelta("2h")
        )
        df.loc[mask] = df.loc[mask] / 2.0
    # Interpolate the short March gaps only.
    return df.interpolate(method="time", limit=8, limit_area="inside")


def trim_leading_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Set each client's values before its first non-zero reading to NaN."""
    nonzero = df.to_numpy() > 0
    started = np.maximum.accumulate(nonzero, axis=0)
    out = df.copy()
    out = out.mask(~started)
    return out


def to_hourly(df15: pd.DataFrame) -> pd.DataFrame:
    """Average 15-minute kW readings into hourly kW (equal to kWh per hour).

    Readings are end-labelled, so (00:00, 01:00] becomes the hour starting at
    00:00. An hour whose readings are all missing stays missing.
    """
    hourly = df15.resample("h", closed="right", label="left").mean()
    return hourly.astype("float32")


# --- Client selection -------------------------------------------------------
def longest_zero_run(values: np.ndarray) -> int:
    best = run = 0
    for v in values:
        run = run + 1 if v == 0 else 0
        best = max(best, run)
    return best


def client_summary(hourly: pd.DataFrame) -> pd.DataFrame:
    """Per-client statistics on the study period, used to pick the subset."""
    rows = []
    for c in hourly.columns:
        v = hourly[c].to_numpy()
        finite = np.isfinite(v)
        vf = v[finite]
        rows.append(
            {
                "client": c,
                "missing_frac": 1.0 - finite.mean(),
                "zero_frac": float((vf == 0).mean()) if len(vf) else 1.0,
                "longest_zero_run_h": longest_zero_run(np.nan_to_num(v, nan=0.0)),
                "mean_kw": float(vf.mean()) if len(vf) else 0.0,
            }
        )
    s = pd.DataFrame(rows).set_index("client")
    s["eligible"] = (
        (s["missing_frac"] < 0.001)
        & (s["zero_frac"] < 0.01)
        & (s["longest_zero_run_h"] < 24)
        & (s["mean_kw"] > 0)
    )
    return s


def select_clients(summary: pd.DataFrame, n: int) -> list[str]:
    """Pick ``n`` eligible clients spread evenly from smallest to largest load.

    Deterministic: eligible clients are sorted by mean load and taken at
    evenly spaced ranks, so the subset spans small and large consumers.
    """
    elig = summary[summary["eligible"]].sort_values("mean_kw")
    if len(elig) <= n:
        return list(elig.index)
    idx = np.unique(np.round(np.linspace(0, len(elig) - 1, n)).astype(int))
    return list(elig.index[idx])


# --- Pipeline ---------------------------------------------------------------
def prepare(
    data_dir: Path,
    n_clients: int = config.N_CLIENTS,
    df15: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Raw 15-minute data -> cleaned hourly data for the selected clients.

    Writes ``processed/hourly.parquet``, ``processed/clients.json`` and
    ``processed/client_summary.csv`` under ``data_dir``.
    """
    data_dir = Path(data_dir)
    if df15 is None:
        df15 = read_raw(download_raw(data_dir))
    df15 = trim_leading_zeros(df15)
    df15 = fix_dst(df15)
    hourly = to_hourly(df15)
    hourly = hourly.loc[config.STUDY_START : config.STUDY_END]
    hourly = hourly.asfreq("h")

    summary = client_summary(hourly)
    chosen = select_clients(summary, n_clients)
    summary["selected"] = summary.index.isin(chosen)

    out = data_dir / "processed"
    out.mkdir(parents=True, exist_ok=True)
    hourly[chosen].to_parquet(out / "hourly.parquet")
    summary.to_csv(out / "client_summary.csv")
    with open(out / "clients.json", "w") as f:
        json.dump(
            {
                "n_requested": n_clients,
                "n_eligible": int(summary["eligible"].sum()),
                "clients": chosen,
            },
            f,
            indent=2,
        )
    print(
        f"Prepared {len(chosen)} clients ({int(summary['eligible'].sum())} eligible "
        f"of {len(summary)}), {len(hourly)} hourly steps -> {out}"
    )
    return hourly[chosen]


def load_hourly(data_dir: Path) -> pd.DataFrame:
    path = Path(data_dir) / "processed" / "hourly.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m elecforecast prepare` first."
        )
    df = pd.read_parquet(path)
    return df.asfreq("h")
