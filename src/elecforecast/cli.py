"""Command line entry point: ``python -m elecforecast <command>``.

Commands, in order:

  prepare   download, clean, resample to hourly, pick the client subset
  tune      grid search over the six backtest folds (point metrics only)
  backtest  rerun the backtest with the chosen settings, with intervals
  test      the single evaluation on Oct-Dec 2014 (refuses to run twice)
  report    main tables (CSV + Markdown) and figures
  all       tune, backtest, test, report
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from . import backtest, config, data, metrics, plots

POINT_ORDER = ["naive_week", "naive_day", "ridge", "rf"]
INTERVAL_ORDER = ["none", "insample", "split", "cqr"]


# --- helpers ----------------------------------------------------------------
def _settings(args):
    grids = config.QUICK_GRIDS if args.quick else config.GRIDS
    n_est = config.QUICK_RF_N_ESTIMATORS if args.quick else config.RF_N_ESTIMATORS
    return grids, n_est


def _load(args) -> pd.DataFrame:
    hourly = data.load_hourly(args.data_dir)
    if args.n_clients:
        hourly = hourly.iloc[:, : args.n_clients]
    return hourly


def _best_specs(args) -> list[tuple[str, dict]]:
    path = Path(args.results_dir) / "best_params.json"
    grids, _ = _settings(args)
    if path.exists():
        best = json.loads(path.read_text())
    else:
        print(f"WARNING: {path} missing, using the first grid point of each model. "
              "Run `tune` first for the real experiment.")
        best = {m: g[0] for m, g in grids.items()}
    return [(m, best[m]) for m in POINT_ORDER if m in best]


def _sort(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_m"] = df["model"].map({m: i for i, m in enumerate(POINT_ORDER)})
    df["_i"] = df["interval"].map({m: i for i, m in enumerate(INTERVAL_ORDER)})
    return df.sort_values(["_i", "_m"]).drop(columns=["_m", "_i"]).reset_index(drop=True)


# --- commands ---------------------------------------------------------------
def cmd_prepare(args):
    df15 = None
    if args.synthetic:
        from .synthetic import make_raw

        print("Using SYNTHETIC data (smoke test only).")
        df15 = make_raw(n_clients=max(args.n_clients or 12, 4))
    data.prepare(args.data_dir, n_clients=args.n_clients or config.N_CLIENTS, df15=df15)


def cmd_tune(args):
    hourly = _load(args)
    grids, n_est = _settings(args)
    specs = [(m, p) for m in POINT_ORDER for p in grids[m]]
    print(f"Tuning {len(specs)} settings x {hourly.shape[1]} clients x "
          f"{len(config.BACKTEST_MONTHS)} folds")
    t0 = time.time()
    preds = backtest.run_all(hourly, config.BACKTEST_MONTHS, specs, config.ALPHA,
                             intervals=False, n_estimators=n_est, seed=config.SEED,
                             n_jobs=args.n_jobs)
    summ = metrics.summarize_backtest(preds, config.ALPHA, group=["model", "params", "interval"])
    summ = summ[["model", "params", "cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "cv_mae_std",
                 "cv_nmae_mean", "cv_nmae_std"]].sort_values(["model", "cv_rmse_mean"])
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "tuning.csv", index=False)

    best = {}
    for m in POINT_ORDER:
        rows = summ[summ["model"] == m]
        top = rows.iloc[0]["params"]
        best[m] = next(p for p in grids[m] if repr(sorted(p.items())) == top)
    (out / "best_params.json").write_text(json.dumps(best, indent=2))
    print(summ.to_string(index=False))
    print(f"Best settings (lowest mean backtest RMSE): {best}  [{time.time() - t0:.0f}s]")


def cmd_backtest(args):
    hourly = _load(args)
    _, n_est = _settings(args)
    specs = _best_specs(args)
    t0 = time.time()
    preds = backtest.run_all(hourly, config.BACKTEST_MONTHS, specs, config.ALPHA,
                             intervals=True, n_estimators=n_est, seed=config.SEED,
                             n_jobs=args.n_jobs)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out / "backtest_predictions.parquet")
    summ = _sort(metrics.summarize_backtest(preds, config.ALPHA))
    summ.to_csv(out / "cv_summary.csv", index=False)
    print(summ.to_string(index=False))
    print(f"[{time.time() - t0:.0f}s]")


def cmd_test(args):
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "TEST_SET_USED"
    if marker.exists() and not args.force:
        raise SystemExit(
            f"The test set was already used ({marker.read_text().strip()}). It is meant to be "
            "used once. Pass --force only if you really mean to rerun it, and say so in the report."
        )
    hourly = _load(args)
    _, n_est = _settings(args)
    specs = _best_specs(args)
    preds = backtest.run_all(hourly, config.TEST_MONTHS, specs, config.ALPHA,
                             intervals=True, n_estimators=n_est, seed=config.SEED,
                             n_jobs=args.n_jobs)
    preds.to_parquet(out / "test_predictions.parquet")
    summ = _sort(metrics.summarize_test(preds, config.ALPHA))
    summ.to_csv(out / "test_summary.csv", index=False)
    marker.write_text(f"run at {pd.Timestamp.now():%Y-%m-%d %H:%M} with settings {dict(specs)}\n")
    print(summ.to_string(index=False))


def _fmt(mean, std, digits):
    if pd.isna(mean):
        return ""
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if pd.notna(std) else f"{mean:.{digits}f}"


def _num(v, digits):
    return "" if pd.isna(v) else f"{v:.{digits}f}"


def cmd_report(args):
    out = Path(args.results_dir)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    cv = pd.read_csv(out / "cv_summary.csv")
    test_path = out / "test_summary.csv"
    test = pd.read_csv(test_path) if test_path.exists() else None
    table = cv if test is None else cv.merge(test, on=["model", "interval"], how="left")
    table = _sort(table)
    table.to_csv(out / "main_table.csv", index=False)

    lines = ["# Main results", "",
             f"Backtest: mean ± std over {len(config.BACKTEST_MONTHS)} monthly folds "
             f"({config.BACKTEST_MONTHS[0]} to {config.BACKTEST_MONTHS[-1]}) of the "
             "across-client average. Test: Oct-Dec 2014, single score.", "",
             "## Point forecasts", "",
             "| Method | CV RMSE (kW) | CV MAE (kW) | CV nMAE | Test RMSE | Test MAE | Test nMAE |",
             "|---|---|---|---|---|---|---|"]
    for _, r in table[table["interval"] == "none"].iterrows():
        lines.append(
            f"| {plots.label(r['model'], 'none')} | {_fmt(r['cv_rmse_mean'], r['cv_rmse_std'], 2)} | "
            f"{_fmt(r['cv_mae_mean'], r['cv_mae_std'], 2)} | {_fmt(r['cv_nmae_mean'], r['cv_nmae_std'], 3)} | "
            f"{_num(r.get('test_rmse'), 2)} | {_num(r.get('test_mae'), 2)} | {_num(r.get('test_nmae'), 3)} |"
        )
    lines += ["", f"## {int(100 * (1 - config.ALPHA))}% prediction intervals", "",
              "| Method | CV coverage | CV width (kW) | CV width (% of mean) | CV interval score "
              "| Test coverage | Test width (kW) | Test width (%) | Test interval score |",
              "|---|---|---|---|---|---|---|---|---|"]
    for _, r in table[table["interval"] != "none"].iterrows():
        lines.append(
            f"| {plots.label(r['model'], r['interval'])} | "
            f"{_fmt(r['cv_coverage_mean'], r['cv_coverage_std'], 3)} | "
            f"{_fmt(r['cv_width_mean'], r['cv_width_std'], 1)} | "
            f"{_fmt(100 * r['cv_rel_width_mean'], 100 * r['cv_rel_width_std'], 1)} | "
            f"{_fmt(r['cv_interval_score_mean'], r['cv_interval_score_std'], 1)} | "
            f"{_num(r.get('test_coverage'), 3)} | {_num(r.get('test_width'), 1)} | "
            f"{_num(100 * r['test_rel_width'] if 'test_rel_width' in r else float('nan'), 1)} | "
            f"{_num(r.get('test_interval_score'), 1)} |"
        )
    (out / "main_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Figures
    try:
        summary = pd.read_csv(Path(args.data_dir) / "processed" / "client_summary.csv", index_col=0)
        plots.data_overview(data.load_hourly(args.data_dir), summary, figs / "data_overview.png")
    except FileNotFoundError as e:
        print(f"skipping data figure: {e}")
    plots.coverage_vs_width(cv, config.ALPHA, figs / "coverage_vs_width.png")
    preds_path = out / "test_predictions.parquet"
    if preds_path.exists():
        preds = pd.read_parquet(preds_path)
        client = sorted(preds["client"].astype(str).unique())[len(preds["client"].unique()) // 2]
        plots.example_forecast(preds, client, "rf", "cqr", figs / "example_forecast.png")
        plots.coverage_by_hour(preds, config.ALPHA, figs / "coverage_by_hour.png")
        plots.per_client_scatter(preds, config.ALPHA, figs / "coverage_per_client.png")
    print(f"Tables and figures written to {out}")


def cmd_all(args):
    cmd_tune(args)
    cmd_backtest(args)
    cmd_test(args)
    cmd_report(args)


def main(argv=None):
    p = argparse.ArgumentParser(prog="elecforecast", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["prepare", "tune", "backtest", "test", "report", "all"])
    p.add_argument("--data-dir", type=Path, default=config.DEFAULT_DATA_DIR)
    p.add_argument("--results-dir", type=Path, default=config.DEFAULT_RESULTS_DIR)
    p.add_argument("--n-clients", type=int, default=None,
                   help=f"prepare: subset size (default {config.N_CLIENTS}); "
                        "other commands: use only the first N prepared clients")
    p.add_argument("--n-jobs", type=int, default=-1, help="parallel jobs (one client per job)")
    p.add_argument("--quick", action="store_true", help="small grids and forests, for smoke runs")
    p.add_argument("--synthetic", action="store_true", help="prepare: use synthetic data")
    p.add_argument("--force", action="store_true", help="test: allow rerunning the test set")
    args = p.parse_args(argv)
    {"prepare": cmd_prepare, "tune": cmd_tune, "backtest": cmd_backtest, "test": cmd_test,
     "report": cmd_report, "all": cmd_all}[args.command](args)


if __name__ == "__main__":
    main()
