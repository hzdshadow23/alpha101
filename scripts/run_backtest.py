#!/usr/bin/env python3
"""Compute all 101 alphas on the universe and backtest each one.

Outputs:
  results/alpha_performance.csv - per-alpha metrics table
  results/REPORT.md             - ranked summary report
  results/top10_cumulative.png  - cumulative PnL chart of the top 10 alphas
"""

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

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def main():
    print("Loading market data...")
    inputs = load_inputs()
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

    os.makedirs(RESULTS_DIR, exist_ok=True)
    perf = pd.DataFrame(rows).set_index("alpha")
    perf.sort_values("sharpe", ascending=False).to_csv(
        os.path.join(RESULTS_DIR, "alpha_performance.csv"), float_format="%.4f")

    write_report(perf, close)
    plot_top10(perf, pnls)
    print(f"Results written to {os.path.abspath(RESULTS_DIR)}")


def write_report(perf: pd.DataFrame, close: pd.DataFrame):
    ranked = perf.sort_values("sharpe", ascending=False)
    lines = [
        "# Alpha101 Backtest Report",
        "",
        f"- Universe: {close.shape[1]} liquid US large caps",
        f"- Period: {close.index[0].date()} to {close.index[-1].date()} "
        "(first 300 days used as warm-up)",
        "- Portfolio: daily rank-demeaned dollar-neutral long-short, "
        "unit gross exposure, next-day close-to-close returns, no costs",
        "",
        f"- Alphas with positive Sharpe: {(ranked['sharpe'] > 0).sum()} / {len(ranked)}",
        f"- Mean Sharpe: {ranked['sharpe'].mean():.2f}",
        f"- Mean |IC|: {ranked['mean_ic'].abs().mean():.4f}",
        "",
        "## All alphas ranked by Sharpe",
        "",
        "| Alpha | Sharpe | Ann. Return | Ann. Vol | Max DD | Turnover | Mean IC | IC IR | Hit Rate |",
        "|-------|-------:|------------:|---------:|-------:|---------:|--------:|------:|---------:|",
    ]
    for name, r in ranked.iterrows():
        lines.append(
            f"| {name} | {r.get('sharpe', float('nan')):+.2f} "
            f"| {r.get('ann_return', float('nan')):+.1%} "
            f"| {r.get('ann_vol', float('nan')):.1%} "
            f"| {r.get('max_drawdown', float('nan')):.1%} "
            f"| {r.get('turnover', float('nan')):.2f} "
            f"| {r.get('mean_ic', float('nan')):+.4f} "
            f"| {r.get('ic_ir', float('nan')):+.2f} "
            f"| {r.get('hit_rate', float('nan')):.1%} |")
    lines.append("")
    with open(os.path.join(RESULTS_DIR, "REPORT.md"), "w") as f:
        f.write("\n".join(lines))


def plot_top10(perf: pd.DataFrame, pnls: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = perf["sharpe"].sort_values(ascending=False).head(10).index
    fig, ax = plt.subplots(figsize=(11, 6))
    for name in top:
        cum = (1 + pnls[name]).cumprod()
        ax.plot(cum.index, cum, label=f"{name} (SR {perf.loc[name, 'sharpe']:.2f})",
                linewidth=1.2)
    ax.set_title("Top 10 alphas by Sharpe - cumulative long-short PnL (unit gross)")
    ax.set_ylabel("Cumulative return")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "top10_cumulative.png"), dpi=150)


if __name__ == "__main__":
    main()
