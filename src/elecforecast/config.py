"""Experiment settings, fixed before any tuning.

Everything that decides what the main table contains lives here so that the
run is reproducible: the study period, the backtest and test months, the
client subset size, the nominal coverage and the hyperparameter grids.
"""

from __future__ import annotations

from pathlib import Path

# --- Data -------------------------------------------------------------------
RAW_URL = (
    "https://archive.ics.uci.edu/static/public/321/"
    "electricityloaddiagrams20112014.zip"
)
RAW_FILENAME = "LD2011_2014.txt"

DEFAULT_DATA_DIR = Path("data")
DEFAULT_RESULTS_DIR = Path("results")

# Study period: the 2012-2014 portion where nearly all clients are active.
STUDY_START = "2012-01-01 00:00"
STUDY_END = "2014-12-31 23:00"  # inclusive, last hourly value

# Size of the client subset used for the main experiments.
N_CLIENTS = 50

# --- Splits -----------------------------------------------------------------
# Rolling-origin backtest inside the training period: forecast one month,
# calibrate on the month right before it, train on everything before that.
BACKTEST_MONTHS = ["2014-04", "2014-05", "2014-06", "2014-07", "2014-08", "2014-09"]
# Held-out test months (Oct-Dec 2014), used exactly once at the end with the
# same monthly protocol.
TEST_MONTHS = ["2014-10", "2014-11", "2014-12"]

# --- Intervals --------------------------------------------------------------
ALPHA = 0.10  # 90 percent prediction intervals

# --- Models -----------------------------------------------------------------
SEED = 0
RF_N_ESTIMATORS = 200  # capped, see the Risks section of the proposal

# Hyperparameter grids searched with the rolling-origin backtest.
GRIDS: dict[str, list[dict]] = {
    "naive_day": [{}],
    "naive_week": [{}],
    "ridge": [{"alpha": a} for a in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)],
    "rf": [
        {"max_features": mf, "min_samples_leaf": msl, "max_depth": None}
        for mf in (0.33, 0.66)
        for msl in (5, 20)
    ],
}

# Reduced settings for a fast smoke run (``--quick``).
QUICK_GRIDS: dict[str, list[dict]] = {
    "naive_day": [{}],
    "naive_week": [{}],
    "ridge": [{"alpha": a} for a in (1.0, 100.0)],
    "rf": [{"max_features": 0.5, "min_samples_leaf": 10, "max_depth": None}],
}
QUICK_RF_N_ESTIMATORS = 30

# The baseline that every other model is compared against.
BASELINE = "naive_week"
