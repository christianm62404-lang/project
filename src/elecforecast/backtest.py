"""Rolling-origin backtest harness.

For every forecast month M (a *fold*):

* **train**: all feature rows before the start of month M-1,
* **calibrate**: month M-1 (the conformal calibration window),
* **forecast**: month M.

One model is fitted per client and fold on the training rows and used for
both the point forecast and the calibration residuals, so the calibration
residuals are out-of-sample and never overlap the forecast month. The same
protocol runs on the backtest months (to choose settings) and, once, on the
test months.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import conformal, features
from .models import make_model


@dataclass(frozen=True)
class Fold:
    name: str  # forecast month, e.g. "2014-04"
    cal_start: pd.Timestamp  # = end of training data
    forecast_start: pd.Timestamp
    forecast_end: pd.Timestamp  # exclusive


def make_folds(months: list[str]) -> list[Fold]:
    folds = []
    for m in months:
        start = pd.Timestamp(m + "-01")
        folds.append(
            Fold(
                name=m,
                cal_start=start - pd.offsets.MonthBegin(1),
                forecast_start=start,
                forecast_end=start + pd.offsets.MonthBegin(1),
            )
        )
    return folds


def split_fold(frame: pd.DataFrame, fold: Fold):
    idx = frame.index
    train = frame[idx < fold.cal_start]
    cal = frame[(idx >= fold.cal_start) & (idx < fold.forecast_start)]
    test = frame[(idx >= fold.forecast_start) & (idx < fold.forecast_end)]
    return train, cal, test


def _clip(a):
    # Consumption is never negative; clipping a lower bound at 0 cannot remove
    # a true value from the interval, so coverage is unaffected.
    return np.maximum(np.asarray(a, dtype=float), 0.0)


def run_client(
    client: str,
    series: pd.Series,
    folds: list[Fold],
    specs: list[tuple[str, dict]],
    alpha: float,
    intervals: bool,
    n_estimators: int,
    seed: int,
) -> pd.DataFrame:
    """Forecasts (and intervals) for one client over all folds and models.

    Returns long-format predictions with columns
    ``client, fold, time, model, params, interval, y, pred, lo, hi``.
    """
    frame = features.build_features(series)
    out = []
    qs = (alpha / 2, 1 - alpha / 2)
    for fold in folds:
        train, cal, test = split_fold(frame, fold)
        if len(train) == 0 or len(cal) == 0 or len(test) == 0:
            continue
        y_cal, y_test = cal["y"].to_numpy(), test["y"].to_numpy()
        for name, params in specs:
            model = make_model(name, params, n_estimators=n_estimators, seed=seed)
            model.fit(train)
            p_test = _clip(model.predict(test))
            rows = {"none": (p_test, None, None)}

            if intervals:
                p_cal = _clip(model.predict(cal))
                sc = conformal.SplitConformal(alpha).fit(y_cal, p_cal)
                lo, hi = sc.predict(p_test)
                rows["split"] = (p_test, _clip(lo), hi)

                if name in ("ridge", "rf"):
                    p_tr = model.predict(train)
                    lo, hi = conformal.insample_interval(
                        train["y"].to_numpy(), p_tr, p_test, alpha
                    )
                    rows["insample"] = (p_test, _clip(lo), hi)

                if getattr(model, "supports_quantiles", False):
                    both = pd.concat([cal, test])
                    qpred = model.predict_quantiles(both, qs)
                    q_cal, q_test = qpred[: len(cal)], qpred[len(cal) :]
                    cqr = conformal.CQR(alpha).fit(y_cal, q_cal[:, 0], q_cal[:, 1])
                    lo, hi = cqr.predict(q_test[:, 0], q_test[:, 1])
                    rows["cqr"] = (p_test, _clip(lo), hi)

            for interval, (p, lo, hi) in rows.items():
                df = pd.DataFrame(
                    {
                        "time": test.index,
                        "y": y_test,
                        "pred": p,
                        "lo": np.nan if lo is None else lo,
                        "hi": np.nan if hi is None else hi,
                    }
                )
                df["client"] = client
                df["fold"] = fold.name
                df["model"] = name
                df["params"] = repr(sorted(params.items()))
                df["interval"] = interval
                out.append(df)
    if not out:
        return pd.DataFrame()
    res = pd.concat(out, ignore_index=True)
    for c in ("client", "fold", "model", "params", "interval"):
        res[c] = res[c].astype("category")
    return res


def run_all(
    hourly: pd.DataFrame,
    months: list[str],
    specs: list[tuple[str, dict]],
    alpha: float,
    intervals: bool,
    n_estimators: int,
    seed: int,
    n_jobs: int = -1,
    verbose: int = 5,
) -> pd.DataFrame:
    """Run ``run_client`` for every client in parallel (one job per client)."""
    folds = make_folds(months)
    parts = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(run_client)(
            c, hourly[c], folds, specs, alpha, intervals, n_estimators, seed
        )
        for c in hourly.columns
    )
    parts = [p for p in parts if len(p)]
    preds = pd.concat(parts, ignore_index=True)
    for c in ("client", "fold", "model", "params", "interval"):
        preds[c] = preds[c].astype(str).astype("category")
    return preds
