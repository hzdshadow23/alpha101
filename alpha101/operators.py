"""Cross-sectional and time-series operators from "101 Formulaic Alphas"
(Kakushadze, 2016), Appendix A.2.

All operators act on wide pandas DataFrames indexed by date with one column
per instrument. Non-integer day counts are floored, as specified in the paper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def _days(d) -> int:
    return int(np.floor(d))


# ---------------------------------------------------------------------------
# Cross-sectional operators
# ---------------------------------------------------------------------------

def rank(x: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank, scaled to (0, 1]."""
    return x.rank(axis=1, pct=True)


def scale(x: pd.DataFrame, a: float = 1.0) -> pd.DataFrame:
    """Rescale x so that sum(abs(x)) = a on each date."""
    return x.mul(a).div(x.abs().sum(axis=1), axis=0)


def indneutralize(x: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Demean x within each group (sector/industry/subindustry) per date."""
    g = groups.reindex(x.columns)
    means = x.T.groupby(g).transform("mean").T
    return x - means


# ---------------------------------------------------------------------------
# Elementwise operators
# ---------------------------------------------------------------------------

def log(x: pd.DataFrame) -> pd.DataFrame:
    return np.log(x)


def sign(x: pd.DataFrame) -> pd.DataFrame:
    return np.sign(x)


def abs_(x: pd.DataFrame) -> pd.DataFrame:
    return x.abs()


def signedpower(x: pd.DataFrame, a) -> pd.DataFrame:
    """sign(x) * |x|^a; `a` may be a scalar or a DataFrame (Alpha#84)."""
    return np.sign(x) * (x.abs() ** a)


def where(cond: pd.DataFrame, a, b):
    """The paper's ternary `cond ? a : b`."""
    if not isinstance(a, pd.DataFrame):
        a = pd.DataFrame(a, index=cond.index, columns=cond.columns)
    return a.where(cond.astype(bool), b)


def elem_max(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    """Elementwise max of two arrays (two-array form of max in the paper)."""
    return np.maximum(x, y)


def elem_min(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    return np.minimum(x, y)


# ---------------------------------------------------------------------------
# Time-series operators
# ---------------------------------------------------------------------------

def delay(x: pd.DataFrame, d) -> pd.DataFrame:
    return x.shift(_days(d))


def delta(x: pd.DataFrame, d) -> pd.DataFrame:
    return x.diff(_days(d))


def ts_sum(x: pd.DataFrame, d) -> pd.DataFrame:
    return x.rolling(_days(d)).sum()


def ts_mean(x: pd.DataFrame, d) -> pd.DataFrame:
    return x.rolling(_days(d)).mean()


def stddev(x: pd.DataFrame, d) -> pd.DataFrame:
    return x.rolling(_days(d)).std()


def ts_min(x: pd.DataFrame, d) -> pd.DataFrame:
    return x.rolling(_days(d)).min()


def ts_max(x: pd.DataFrame, d) -> pd.DataFrame:
    return x.rolling(_days(d)).max()


def correlation(x: pd.DataFrame, y: pd.DataFrame, d) -> pd.DataFrame:
    d = _days(d)
    out = x.rolling(d).corr(y)
    out = out.replace([np.inf, -np.inf], np.nan)
    # A constant window makes corr 0/0 = NaN; treat it as "no relationship"
    # (0) when the underlying data is complete, so persistent cross-sectional
    # ranks (e.g. rank(high)) don't wipe out downstream alphas.
    complete = (x.notna().rolling(d).sum().eq(d)
                & y.notna().rolling(d).sum().eq(d))
    return out.where(~(complete & out.isna()), 0.0)


def covariance(x: pd.DataFrame, y: pd.DataFrame, d) -> pd.DataFrame:
    return x.rolling(_days(d)).cov(y)


def _windowed(x: pd.DataFrame, d: int, func) -> pd.DataFrame:
    """Apply `func` over sliding windows of shape (T-d+1, N, d)."""
    arr = x.to_numpy(dtype=float)
    out = np.full(arr.shape, np.nan)
    if arr.shape[0] >= d:
        win = sliding_window_view(arr, d, axis=0)
        out[d - 1:] = func(win)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _nan_guard(win: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(win).any(axis=-1), np.nan, values)


def ts_rank(x: pd.DataFrame, d) -> pd.DataFrame:
    """Rank of today's value within the past d days, scaled to (0, 1]."""
    d = _days(d)

    def f(win):
        last = win[..., -1:]
        return _nan_guard(win, (win <= last).sum(axis=-1) / d)

    return _windowed(x, d, f)


def ts_argmax(x: pd.DataFrame, d) -> pd.DataFrame:
    """1-based position of the max within the past d days (d = today)."""
    d = _days(d)

    def f(win):
        return _nan_guard(win, np.argmax(win, axis=-1) + 1.0)

    return _windowed(x, d, f)


def ts_argmin(x: pd.DataFrame, d) -> pd.DataFrame:
    d = _days(d)

    def f(win):
        return _nan_guard(win, np.argmin(win, axis=-1) + 1.0)

    return _windowed(x, d, f)


def product(x: pd.DataFrame, d) -> pd.DataFrame:
    d = _days(d)

    def f(win):
        return _nan_guard(win, np.prod(win, axis=-1))

    return _windowed(x, d, f)


def decay_linear(x: pd.DataFrame, d) -> pd.DataFrame:
    """Weighted moving average with linearly decaying weights d, d-1, ..., 1."""
    d = _days(d)
    weights = np.arange(1, d + 1, dtype=float)
    weights /= weights.sum()

    def f(win):
        return win @ weights

    return _windowed(x, d, f)
