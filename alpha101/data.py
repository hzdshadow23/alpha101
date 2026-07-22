"""Market data loading (yfinance) and the input fields of the paper.

Input data per Appendix A.3 of the paper:
  returns  - daily close-to-close returns
  open, close, high, low, volume - daily price/volume (split/dividend adjusted)
  vwap     - daily volume-weighted average price; approximated here as
             (high + low + close) / 3 since true intraday VWAP is not
             available from daily data
  cap      - market cap (static snapshot from yfinance, cached)
  adv{d}   - average daily volume for the past d days. The paper defines adv
             in dollar terms; we use share volume so that direct comparisons
             against `volume` (Alphas #7, #17, #21, #43, #100) remain
             dimensionally consistent, matching common open-source practice.
  IndClass - sector/industry labels from `universe.py`; subindustry falls
             back to industry
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from .universe import UNIVERSE, TICKERS

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


@dataclass
class Inputs:
    """Wide DataFrames (dates x tickers) feeding the alpha formulas."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    vwap: pd.DataFrame
    returns: pd.DataFrame
    cap: pd.DataFrame
    sector: pd.Series
    industry: pd.Series
    _adv_cache: dict = field(default_factory=dict)

    @property
    def subindustry(self) -> pd.Series:
        return self.industry

    def adv(self, d: int) -> pd.DataFrame:
        if d not in self._adv_cache:
            self._adv_cache[d] = self.volume.rolling(d).mean()
        return self._adv_cache[d]


def download_prices(start: str, end: str, cache: bool = True) -> pd.DataFrame:
    """Download daily OHLCV for the universe, caching to data/prices.csv."""
    cache_path = os.path.join(DATA_DIR, "prices.csv")
    if cache and os.path.exists(cache_path):
        return pd.read_csv(cache_path, header=[0, 1], index_col=0, parse_dates=True)

    import yfinance as yf

    raw = yf.download(TICKERS, start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column")
    raw = raw.dropna(how="all")
    if cache:
        os.makedirs(DATA_DIR, exist_ok=True)
        raw.to_csv(cache_path)
    return raw


def fetch_market_caps() -> pd.Series:
    """Fetch a static market-cap snapshot per ticker, cached to CSV.

    Only Alpha#56 uses cap, and only through a cross-sectional rank, so a
    snapshot is an acceptable approximation. Falls back to a price-based
    proxy for tickers where the request fails.
    """
    cache_path = os.path.join(DATA_DIR, "market_caps.csv")
    if os.path.exists(cache_path):
        s = pd.read_csv(cache_path, index_col=0).iloc[:, 0]
        s.index.name = None
        return s

    import yfinance as yf

    caps = {}
    for t in TICKERS:
        try:
            caps[t] = float(yf.Ticker(t).fast_info["marketCap"])
        except Exception:
            caps[t] = np.nan
    s = pd.Series(caps)
    os.makedirs(DATA_DIR, exist_ok=True)
    s.to_csv(cache_path)
    return s


def load_inputs(start: str = "2020-01-01", end: str = "2026-07-01") -> Inputs:
    raw = download_prices(start, end)

    def wide(fieldname: str) -> pd.DataFrame:
        df = raw[fieldname].copy()
        return df.reindex(columns=TICKERS)

    open_, high, low = wide("Open"), wide("High"), wide("Low")
    close, volume = wide("Close"), wide("Volume")
    volume = volume.replace(0, np.nan)
    vwap = (high + low + close) / 3.0
    returns = close.pct_change()

    caps = fetch_market_caps()
    proxy = (close * volume).rolling(20).mean().iloc[-1]
    caps = caps.fillna(proxy)
    cap = pd.DataFrame(
        np.tile(caps.reindex(TICKERS).to_numpy(), (len(close), 1)),
        index=close.index, columns=TICKERS,
    )

    sector = pd.Series({t: UNIVERSE[t][0] for t in TICKERS})
    industry = pd.Series({t: UNIVERSE[t][1] for t in TICKERS})

    return Inputs(open=open_, high=high, low=low, close=close, volume=volume,
                  vwap=vwap, returns=returns, cap=cap,
                  sector=sector, industry=industry)
