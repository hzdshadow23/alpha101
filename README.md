# alpha101

A from-scratch Python implementation of all **101 formulaic alphas** from
Zura Kakushadze, *"101 Formulaic Alphas"* (Wilmott, 2016;
[arXiv:1601.00991](https://arxiv.org/abs/1601.00991)), with a cross-sectional
long-short backtest on real US equity data.

## What's inside

| Path | Purpose |
|------|---------|
| `alpha101/operators.py` | The paper's operator set (`rank`, `ts_rank`, `decay_linear`, `indneutralize`, ...) as vectorized pandas/numpy functions |
| `alpha101/alphas.py` | All 101 alphas, transcribed 1:1 from Appendix A.1; each docstring quotes the original formula, describes in plain English what the factor measures, and explains why it matters |
| `alpha101/universe.py` | 74 liquid US large caps with sector/industry labels for the `IndNeutralize` alphas |
| `alpha101/data.py` | yfinance data loading + the paper's input fields (`vwap`, `adv{d}`, `cap`, ...) |
| `alpha101/backtest.py` | Rank-demeaned dollar-neutral long-short backtest with Sharpe/IC/turnover metrics |
| `scripts/run_backtest.py` | Computes and backtests all 101 alphas, writes `results/` |
| `tests/` | Unit tests for every operator + smoke tests for all 101 alphas |
| `results/` | Backtest output: metrics CSV, ranked report, top-10 chart |

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_backtest.py                # core universe -> results/
python scripts/run_backtest.py --universe qqq # Nasdaq-100    -> results/qqq/
python -m pytest tests/                       # run the test suite
```

## Backtest methodology

- **Universe**: two are available, selected with `--universe`:
  - `core` (default) — 74 liquid US large caps across all 11 GICS-like sectors.
  - `qqq` — the **QQQ / Nasdaq-100** components (~93 names, tech-concentrated,
    no financials). Defined in `universe.py:QQQ_UNIVERSE`.
- **Data**: daily adjusted OHLCV from Yahoo Finance (2020 to mid-2026);
  the first 300 days are warm-up for long lookback windows.
- **Portfolio**: each day the signal is converted to cross-sectional
  percentile ranks, demeaned (dollar-neutral), and normalized to unit gross
  exposure; positions earn the next day's close-to-close return.
- **No transaction costs** — metrics are gross, meant for comparing alphas,
  not as a live-trading claim.

Each run writes an `alpha_performance.csv`, a `REPORT.md` (with an explicit
**top-10 by Sharpe** section), and a `top10_cumulative.png` chart:
the [core report](results/REPORT.md) and the [QQQ report](results/qqq/REPORT.md).

**Top 10 by Sharpe on the QQQ / Nasdaq-100 universe** (2020–2026, gross, no
costs; all 101 alphas ran, 35 with positive Sharpe):

| Rank | Alpha | Sharpe | Ann. Return | Max DD | Mean IC |
|-----:|-------|-------:|------------:|-------:|--------:|
| 1 | alpha021 | +0.89 | +6.3% | -11.6% | +0.0083 |
| 2 | alpha042 | +0.51 | +3.8% | -13.1% | -0.0002 |
| 3 | alpha007 | +0.50 | +3.2% | -11.8% | +0.0071 |
| 4 | alpha043 | +0.49 | +3.3% | -15.3% | +0.0055 |
| 5 | alpha097 | +0.49 | +2.4% | -7.1% | +0.0005 |
| 6 | alpha064 | +0.47 | +2.5% | -7.5% | +0.0031 |
| 7 | alpha059 | +0.42 | +1.9% | -9.0% | +0.0010 |
| 8 | alpha029 | +0.34 | +2.5% | -9.7% | +0.0072 |
| 9 | alpha100 | +0.34 | +1.7% | -10.8% | +0.0047 |
| 10 | alpha020 | +0.34 | +2.7% | -13.3% | +0.0039 |

(The core-universe top 10 is led by alpha089 at +0.82 — see its report. The two
universes surface largely different winners, which is expected given QQQ's
tech concentration and lack of financials.)

## Understanding each factor

Every alpha in [`alpha101/alphas.py`](alpha101/alphas.py) is documented inline
with three things: the original formula from the paper, a plain-English
description of **what** the factor measures, and a **"Why it matters"** note on
the economic intuition it is trying to capture (crowding, mean reversion,
momentum exhaustion, liquidity lead-lag, and so on). Read the docstring above
any `alphaNNN` function to understand that signal without decoding the
pseudocode. For example:

```python
def alpha003(d: Inputs):
    """(-1 * correlation(rank(open), rank(volume), 10))

    Negated 10-day correlation between the cross-sectional rank of the open and
    the rank of volume.

    Why it matters: This is the canonical price-volume divergence test: a rally
    that needs heavy volume to sustain itself is weak, so the alpha prefers
    names rising on light volume.
    """
```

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
