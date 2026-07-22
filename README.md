# alpha101

A from-scratch Python implementation of all **101 formulaic alphas** from
Zura Kakushadze, *"101 Formulaic Alphas"* (Wilmott, 2016;
[arXiv:1601.00991](https://arxiv.org/abs/1601.00991)), with a cross-sectional
long-short backtest on real US equity data.

## What's inside

| Path | Purpose |
|------|---------|
| `alpha101/operators.py` | The paper's operator set (`rank`, `ts_rank`, `decay_linear`, `indneutralize`, ...) as vectorized pandas/numpy functions |
| `alpha101/alphas.py` | All 101 alphas, transcribed 1:1 from Appendix A.1; each docstring quotes the original formula |
| `alpha101/universe.py` | 74 liquid US large caps with sector/industry labels for the `IndNeutralize` alphas |
| `alpha101/data.py` | yfinance data loading + the paper's input fields (`vwap`, `adv{d}`, `cap`, ...) |
| `alpha101/backtest.py` | Rank-demeaned dollar-neutral long-short backtest with Sharpe/IC/turnover metrics |
| `scripts/run_backtest.py` | Computes and backtests all 101 alphas, writes `results/` |
| `tests/` | Unit tests for every operator + smoke tests for all 101 alphas |
| `results/` | Backtest output: metrics CSV, ranked report, top-10 chart |

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_backtest.py   # downloads data on first run, caches to data/
python -m pytest tests/          # run the test suite
```

## Backtest methodology

- **Universe**: 74 liquid US large caps across all 11 GICS-like sectors.
- **Data**: daily adjusted OHLCV from Yahoo Finance (2020 to mid-2026);
  the first 300 days are warm-up for long lookback windows.
- **Portfolio**: each day the signal is converted to cross-sectional
  percentile ranks, demeaned (dollar-neutral), and normalized to unit gross
  exposure; positions earn the next day's close-to-close return.
- **No transaction costs** — metrics are gross, meant for comparing alphas,
  not as a live-trading claim.

See [`results/REPORT.md`](results/REPORT.md) for the full ranked table.

## Implementation notes / deviations from the paper

- `vwap` is approximated as `(high + low + close) / 3` (true intraday VWAP
  is not available from daily data).
- `adv{d}` uses average **share** volume rather than dollar volume so that
  direct comparisons against `volume` (Alphas #7, #17, #21, #43, #100) stay
  dimensionally consistent — the common open-source convention.
- `cap` (used only by Alpha#56, through a rank) is a static market-cap
  snapshot cached in `data/market_caps.csv`.
- `IndClass.subindustry` falls back to the industry label; the paper allows
  any binary industry classification.
- Non-integer lookback windows are floored, per Appendix A.2.
- `ts_argmax`/`ts_argmin` return the 1-based position of the extremum within
  the trailing window (position d = today).

## Disclaimer

For research/education only. Nothing here is investment advice; backtest
results are hypothetical, cost-free, and survivorship-biased (current
constituents applied to history).
