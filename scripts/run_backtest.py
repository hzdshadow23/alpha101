#!/usr/bin/env python3
"""Compute all 101 alphas on a chosen universe and backtest each one.

Usage:
  python scripts/run_backtest.py               # core universe -> results/
  python scripts/run_backtest.py --universe qqq # Nasdaq-100  -> results/qqq/

Outputs (under the universe's results dir):
  alpha_performance.csv - per-alpha metrics table
  REPORT.md             - ranked summary report incl. an explicit top-10
  top10_cumulative.png  - cumulative PnL chart of the top 10 alphas
"""

import argparse
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from alpha101.alphas import ALL_ALPHAS, compute_alpha
from alpha101.backtest import run_backtest
from alpha101.data import load_inputs

BASE_RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

UNIVERSE_LABEL = {
    "core": "74 liquid US large caps (all 11 sectors)",
    "qqq": "QQQ / Nasdaq-100 components (~93 names, tech-concentrated)",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", default="core", choices=["core", "qqq"],
                        help="which universe to backtest (default: core)")
    args = parser.parse_args()

    results_dir = BASE_RESULTS if args.universe == "core" else os.path.join(
        BASE_RESULTS, args.universe)
    os.makedirs(results_dir, exist_ok=True)

    print(f"Loading market data for universe '{args.universe}'...")
    inputs = load_inputs(universe=args.universe)
    close = inputs.close
    print(f"Universe: {close.shape[1]} tickers, "
          f"{close.shape[0]} trading days "
          f"({close.index[0].date()} to {close.index[-1].date()})")

    rows = []
    pnls = {}
    t0 = time.time()
    for i in sorted(ALL_ALPHAS):
        name = f"alpha{i:03d}"
        try:
            signal = compute_alpha(i, inputs)
            result = run_backtest(name, signal, close)
            rows.append({"alpha": name, **result.metrics})
            pnls[name] = result.daily_pnl
            m = result.metrics
            print(f"{name}: sharpe={m['sharpe']:+.2f} ic={m['mean_ic']:+.4f} "
                  f"ann_ret={m['ann_return']:+.1%}")
        except Exception:
            print(f"{name}: FAILED")
            traceback.print_exc()
            rows.append({"alpha": name, "sharpe": np.nan})
    print(f"Done in {time.time() - t0:.1f}s")

    perf = pd.DataFrame(rows).set_index("alpha")
    ranked = perf.sort_values("sharpe", ascending=False)
    ranked.to_csv(os.path.join(results_dir, "alpha_performance.csv"),
                  float_format="%.4f")

    print_top10(ranked, args.universe)
    write_report(ranked, close, args.universe, results_dir)
    plot_top10(ranked, pnls, args.universe, results_dir)
    print(f"Results written to {os.path.abspath(results_dir)}")


def print_top10(ranked: pd.DataFrame, universe: str):
    print(f"\n=== TOP 10 ALPHAS by Sharpe on '{universe}' universe ===")
    top = ranked.head(10)
    print(f"{'rank':>4}  {'alpha':<9} {'Sharpe':>7} {'AnnRet':>8} "
          f"{'MaxDD':>7} {'MeanIC':>8} {'IC-IR':>6}")
    for k, (name, r) in enumerate(top.iterrows(), 1):
        print(f"{k:>4}  {name:<9} {r['sharpe']:>+7.2f} {r['ann_return']:>+8.1%} "
              f"{r['max_drawdown']:>7.1%} {r['mean_ic']:>+8.4f} {r['ic_ir']:>+6.2f}")


def write_report(ranked: pd.DataFrame, close: pd.DataFrame, universe: str,
                 results_dir: str):
    def table(df):
        out = ["| Alpha | Sharpe | Ann. Return | Ann. Vol | Max DD | Turnover "
               "| Mean IC | IC IR | Hit Rate |",
               "|-------|-------:|------------:|---------:|-------:|---------:"
               "|--------:|------:|---------:|"]
        for name, r in df.iterrows():
            out.append(
                f"| {name} | {r.get('sharpe', float('nan')):+.2f} "
                f"| {r.get('ann_return', float('nan')):+.1%} "
                f"| {r.get('ann_vol', float('nan')):.1%} "
                f"| {r.get('max_drawdown', float('nan')):.1%} "
                f"| {r.get('turnover', float('nan')):.2f} "
                f"| {r.get('mean_ic', float('nan')):+.4f} "
                f"| {r.get('ic_ir', float('nan')):+.2f} "
                f"| {r.get('hit_rate', float('nan')):.1%} |")
        return out

    lines = [
        f"# Alpha101 Backtest Report - {universe.upper()} universe",
        "",
        f"- Universe: {UNIVERSE_LABEL.get(universe, universe)}",
        f"- Period: {close.index[0].date()} to {close.index[-1].date()} "
        "(first 300 days used as warm-up)",
        "- Portfolio: daily rank-demeaned dollar-neutral long-short, "
        "unit gross exposure, next-day close-to-close returns, no costs",
        "",
        f"- Alphas with positive Sharpe: {(ranked['sharpe'] > 0).sum()} / {len(ranked)}",
        f"- Mean Sharpe: {ranked['sharpe'].mean():.2f}",
        f"- Mean |IC|: {ranked['mean_ic'].abs().mean():.4f}",
        "",
        "## Top 10 alphas by Sharpe",
        "",
        *table(ranked.head(10)),
        "",
        "## All alphas ranked by Sharpe",
        "",
        *table(ranked),
        "",
    ]
    with open(os.path.join(results_dir, "REPORT.md"), "w") as f:
        f.write("\n".join(lines))


def plot_top10(ranked: pd.DataFrame, pnls: dict, universe: str, results_dir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = ranked.head(10).index
    fig, ax = plt.subplots(figsize=(11, 6))
    for name in top:
        cum = (1 + pnls[name]).cumprod()
        ax.plot(cum.index, cum, label=f"{name} (SR {ranked.loc[name, 'sharpe']:.2f})",
                linewidth=1.2)
    ax.set_title(f"Top 10 alphas by Sharpe on {universe.upper()} - "
                 "cumulative long-short PnL (unit gross)")
    ax.set_ylabel("Cumulative return")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "top10_cumulative.png"), dpi=150)


if __name__ == "__main__":
    main()
