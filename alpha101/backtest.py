"""Long-short cross-sectional backtest for alpha signals.

Portfolio construction (identical for every alpha so results are comparable):
  1. Convert the raw signal to cross-sectional percentile ranks.
  2. Demean per date -> dollar-neutral weights.
  3. Normalize to unit gross exposure (sum |w| = 1).
  4. Earn next-day close-to-close returns (signal at t trades into t+1).

Reported metrics: annualized return/vol/Sharpe, max drawdown, mean daily
turnover, mean rank IC (Spearman correlation of signal vs next-day return)
and IC information ratio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class BacktestResult:
    name: str
    daily_pnl: pd.Series
    weights: pd.DataFrame
    metrics: dict


def signal_to_weights(signal: pd.DataFrame, min_names: int = 20) -> pd.DataFrame:
    """Rank-demean-normalize a signal into dollar-neutral unit-gross weights."""
    ranks = signal.rank(axis=1, pct=True)
    demeaned = ranks.sub(ranks.mean(axis=1), axis=0)
    gross = demeaned.abs().sum(axis=1)
    weights = demeaned.div(gross.replace(0, np.nan), axis=0)
    valid = signal.notna().sum(axis=1) >= min_names
    weights = weights.where(valid, other=np.nan) * 1.0
    return weights.fillna(0.0)


def spearman_ic(signal: pd.DataFrame, fwd_returns: pd.DataFrame) -> pd.Series:
    """Daily cross-sectional Spearman rank correlation of signal vs forward return."""
    sr = signal.rank(axis=1)
    fr = fwd_returns.rank(axis=1)
    both = signal.notna() & fwd_returns.notna()
    sr, fr = sr.where(both), fr.where(both)
    n = both.sum(axis=1)
    sx = sr.sub(sr.mean(axis=1), axis=0)
    fy = fr.sub(fr.mean(axis=1), axis=0)
    num = (sx * fy).sum(axis=1)
    den = np.sqrt((sx ** 2).sum(axis=1) * (fy ** 2).sum(axis=1))
    ic = num / den.replace(0, np.nan)
    return ic.where(n >= 3)


def max_drawdown(cum: pd.Series) -> float:
    peak = cum.cummax()
    return float((cum / peak - 1).min())


def run_backtest(name: str, signal: pd.DataFrame, close: pd.DataFrame,
                 warmup: int = 300) -> BacktestResult:
    """Backtest one alpha signal against close-to-close forward returns."""
    fwd = close.pct_change().shift(-1)

    signal = signal.iloc[warmup:]
    fwd = fwd.reindex(signal.index)

    weights = signal_to_weights(signal)
    pnl = (weights * fwd).sum(axis=1).iloc[:-1]  # last day has no fwd return

    ann_ret = pnl.mean() * TRADING_DAYS
    ann_vol = pnl.std() * np.sqrt(TRADING_DAYS)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    turnover = weights.diff().abs().sum(axis=1).mean() / 2

    ic = spearman_ic(signal, fwd)
    mean_ic = ic.mean()
    ic_ir = mean_ic / ic.std() * np.sqrt(TRADING_DAYS) if ic.std() > 0 else np.nan

    cum = (1 + pnl).cumprod()
    metrics = {
        "ann_return": float(ann_ret),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "max_drawdown": max_drawdown(cum),
        "turnover": float(turnover),
        "mean_ic": float(mean_ic),
        "ic_ir": float(ic_ir),
        "hit_rate": float((pnl > 0).mean()),
        "coverage": float(signal.notna().sum(axis=1).mean()),
    }
    return BacktestResult(name=name, daily_pnl=pnl, weights=weights, metrics=metrics)
