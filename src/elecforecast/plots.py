"""Figures for the report and slides."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import metrics  # noqa: E402

LABELS = {
    "naive_week": "Same hour last week",
    "naive_day": "Same hour yesterday",
    "ridge": "Ridge",
    "rf": "Random forest",
}
INTERVAL_LABELS = {
    "split": "split conformal",
    "cqr": "CQR",
    "insample": "in-sample residuals",
}


def label(model: str, interval: str) -> str:
    base = LABELS.get(model, model)
    return base if interval == "none" else f"{base} + {INTERVAL_LABELS.get(interval, interval)}"


def data_overview(hourly: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    """Three weeks of load for three clients, and the spread of client sizes."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [2, 1]})
    sel = summary[summary["selected"]].sort_values("mean_kw")
    picks = [sel.index[0], sel.index[len(sel) // 2], sel.index[-1]]
    window = hourly.loc["2013-03-04":"2013-03-24"]
    for c in picks:
        s = window[c]
        axes[0].plot(s.index, s / s.mean(), lw=0.8, label=f"{c} (mean {s.mean():.0f} kW)")
    axes[0].set_ylabel("load / client mean")
    axes[0].set_title("Hourly load, three weeks of March 2013")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].tick_params(axis="x", labelrotation=30)

    elig = summary[summary["eligible"]]
    bins = np.logspace(np.log10(max(elig["mean_kw"].min(), 1e-1)), np.log10(elig["mean_kw"].max()), 30)
    axes[1].hist(elig["mean_kw"], bins=bins, color="0.75", label="eligible clients")
    axes[1].hist(sel["mean_kw"], bins=bins, color="C0", label="selected subset")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("mean load (kW, log scale)")
    axes[1].set_ylabel("clients")
    axes[1].set_title("Client sizes")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def coverage_vs_width(cv: pd.DataFrame, alpha: float, path: Path) -> None:
    """Backtest coverage against relative width, with fold-to-fold error bars."""
    d = cv[cv["interval"] != "none"].copy()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    markers = {"split": "o", "cqr": "s", "insample": "x"}
    colors = {m: f"C{i}" for i, m in enumerate(LABELS)}
    for _, r in d.iterrows():
        ax.errorbar(
            100 * r["cv_rel_width_mean"],
            r["cv_coverage_mean"],
            xerr=100 * r["cv_rel_width_std"],
            yerr=r["cv_coverage_std"],
            fmt=markers.get(r["interval"], "o"),
            color=colors.get(r["model"], "k"),
            capsize=3,
            label=label(r["model"], r["interval"]),
        )
    ax.axhline(1 - alpha, color="k", ls="--", lw=1, label=f"target {1 - alpha:.2f}")
    ax.set_xlabel("mean interval width (% of client mean load)")
    ax.set_ylabel("empirical coverage")
    ax.set_title("Coverage vs width, rolling backtest (mean ± std over folds)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def example_forecast(preds: pd.DataFrame, client: str, model: str, interval: str, path: Path,
                     days: int = 7) -> None:
    d = preds[(preds["client"] == client) & (preds["model"] == model) & (preds["interval"] == interval)]
    d = d.sort_values("time")
    d = d[d["time"] < d["time"].min() + pd.Timedelta(days=days)]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.fill_between(d["time"], d["lo"], d["hi"], color="C0", alpha=0.25, label="90% interval")
    ax.plot(d["time"], d["pred"], color="C0", lw=1.2, label="forecast")
    ax.plot(d["time"], d["y"], color="k", lw=1, label="actual")
    ax.set_ylabel("kW")
    ax.set_title(f"{client}: {label(model, interval)}, first {days} test days")
    ax.legend(fontsize=8, loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def coverage_by_hour(preds: pd.DataFrame, alpha: float, path: Path) -> None:
    """Conditional coverage by hour of day: marginal coverage can hide gaps."""
    d = preds[preds["interval"] != "none"].copy()
    d["hour"] = pd.to_datetime(d["time"]).dt.hour
    d["covered"] = (d["y"] >= d["lo"]) & (d["y"] <= d["hi"])
    g = d.groupby(["model", "interval", "hour"], observed=True)["covered"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for (m, i), gg in g.groupby(["model", "interval"], observed=True):
        if i == "insample":
            continue
        ax.plot(gg["hour"], gg["covered"], marker=".", label=label(m, i))
    ax.axhline(1 - alpha, color="k", ls="--", lw=1)
    ax.set_xlabel("hour of day")
    ax.set_ylabel("coverage")
    ax.set_title("Test coverage by hour of day")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def per_client_scatter(preds: pd.DataFrame, alpha: float, path: Path) -> None:
    """Per-client test coverage of each conformal method (spread across clients)."""
    d = preds[preds["interval"].isin(["split", "cqr"])]
    pc = metrics.per_client_metrics(d, alpha, by_fold=False)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    groups = list(pc.groupby(["model", "interval"], observed=True))
    ax.boxplot([g["coverage"] for _, g in groups], showfliers=True)
    ax.set_xticks(range(1, len(groups) + 1), [label(m, i) for (m, i), _ in groups],
                  rotation=25, ha="right", fontsize=7)
    ax.axhline(1 - alpha, color="k", ls="--", lw=1)
    ax.set_ylabel("per-client test coverage")
    ax.set_title("Coverage across clients (test period)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
