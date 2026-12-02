"""Point and interval metrics, and how they are aggregated for the tables.

Aggregation order (from the proposal): compute each metric per client, average
across clients, and for the backtest report the mean and standard deviation of
that average across the six folds. The test score is computed per client over
all test hours, averaged across clients, and reported as a single number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(y, pred) -> float:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def mae(y, pred) -> float:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return float(np.mean(np.abs(y - pred)))


def nmae(y, pred) -> float:
    """MAE divided by the mean load, so small and large clients weigh equally."""
    y = np.asarray(y, float)
    denom = np.mean(np.abs(y))
    return float(mae(y, pred) / denom) if denom > 0 else float("nan")


def coverage(y, lo, hi) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def mean_width(lo, hi) -> float:
    return float(np.mean(np.asarray(hi, float) - np.asarray(lo, float)))


def interval_score(y, lo, hi, alpha: float) -> float:
    """Winkler / interval score (Gneiting and Raftery 2007): lower is better.

    Width plus a penalty of ``2 / alpha`` times the miss distance, so it cannot
    be gamed by trading coverage for width.
    """
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    s = (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
    return float(np.mean(s))


POINT_METRICS = ["rmse", "mae", "nmae"]
INTERVAL_METRICS = ["coverage", "width", "rel_width", "interval_score"]


def metrics_for_group(g: pd.DataFrame, alpha: float) -> pd.Series:
    out = {
        "rmse": rmse(g["y"], g["pred"]),
        "mae": mae(g["y"], g["pred"]),
        "nmae": nmae(g["y"], g["pred"]),
    }
    if "lo" in g and g["lo"].notna().all():
        w = mean_width(g["lo"], g["hi"])
        out.update(
            coverage=coverage(g["y"], g["lo"], g["hi"]),
            width=w,
            rel_width=w / float(np.mean(np.abs(g["y"]))),
            interval_score=interval_score(g["y"], g["lo"], g["hi"], alpha),
        )
    else:
        out.update({k: np.nan for k in INTERVAL_METRICS})
    return pd.Series(out)


GROUP = ["model", "interval"]


def per_client_metrics(
    preds: pd.DataFrame, alpha: float, by_fold: bool, group=GROUP
) -> pd.DataFrame:
    keys = list(group) + ["client"] + (["fold"] if by_fold else [])
    return (
        preds.groupby(keys, sort=False, observed=True)
        .apply(lambda g: metrics_for_group(g, alpha), include_groups=False)
        .reset_index()
    )


def summarize_backtest(preds: pd.DataFrame, alpha: float, group=GROUP) -> pd.DataFrame:
    """Mean and std across folds of the across-client average of each metric."""
    group = list(group)
    pc = per_client_metrics(preds, alpha, by_fold=True, group=group)
    metrics = POINT_METRICS + INTERVAL_METRICS
    per_fold = pc.groupby(group + ["fold"], sort=False, observed=True)[metrics].mean()
    agg = per_fold.groupby(group, sort=False, observed=True).agg(["mean", "std"])
    agg.columns = [f"cv_{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()


def summarize_test(preds: pd.DataFrame, alpha: float, group=GROUP) -> pd.DataFrame:
    """One number per metric: per client over all test hours, mean over clients."""
    group = list(group)
    pc = per_client_metrics(preds, alpha, by_fold=False, group=group)
    metrics = POINT_METRICS + INTERVAL_METRICS
    agg = pc.groupby(group, sort=False, observed=True)[metrics].mean()
    agg.columns = [f"test_{m}" for m in agg.columns]
    return agg.reset_index()
