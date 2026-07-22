"""Smoke tests: every alpha computes on synthetic data with sane output."""

import numpy as np
import pandas as pd
import pytest

from alpha101.alphas import ALL_ALPHAS, compute_alpha
from alpha101.data import Inputs

N_DAYS, N_TICKERS = 320, 12


@pytest.fixture(scope="module")
def inputs():
    rng = np.random.default_rng(7)
    idx = pd.date_range("2023-01-02", periods=N_DAYS, freq="B")
    cols = [f"S{i:02d}" for i in range(N_TICKERS)]

    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.02, (N_DAYS, N_TICKERS)), axis=0)),
        index=idx, columns=cols)
    spread = np.abs(rng.normal(0.01, 0.005, (N_DAYS, N_TICKERS)))
    high = close * (1 + spread)
    low = close * (1 - spread)
    open_ = low + (high - low) * rng.uniform(0, 1, (N_DAYS, N_TICKERS))
    volume = pd.DataFrame(
        np.exp(rng.normal(15, 0.5, (N_DAYS, N_TICKERS))),
        index=idx, columns=cols)
    vwap = (high + low + close) / 3
    cap = pd.DataFrame(np.tile(np.exp(rng.normal(25, 1, N_TICKERS)), (N_DAYS, 1)),
                       index=idx, columns=cols)
    sector = pd.Series({c: f"sec{i % 3}" for i, c in enumerate(cols)})
    industry = pd.Series({c: f"ind{i % 4}" for i, c in enumerate(cols)})

    return Inputs(open=open_, high=high, low=low, close=close, volume=volume,
                  vwap=vwap, returns=close.pct_change(), cap=cap,
                  sector=sector, industry=industry)


@pytest.mark.parametrize("i", sorted(ALL_ALPHAS))
def test_alpha_computes(i, inputs):
    out = compute_alpha(i, inputs)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == (N_DAYS, N_TICKERS)
    assert list(out.columns) == list(inputs.close.columns)
    # no +/-inf anywhere
    assert np.isfinite(out.to_numpy()[~np.isnan(out.to_numpy())]).all()
    # the tail of the sample (past all warm-up windows) must produce signal
    tail = out.iloc[-10:]
    assert tail.notna().to_numpy().any(), f"alpha{i:03d} is all-NaN at the tail"
