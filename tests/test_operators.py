import numpy as np
import pandas as pd
import pytest

from alpha101 import operators as op


@pytest.fixture
def df():
    idx = pd.date_range("2024-01-01", periods=10, freq="B")
    return pd.DataFrame(
        {"A": np.arange(10, dtype=float),
         "B": np.arange(10, 0, -1, dtype=float),
         "C": [2.0, 5, 1, 4, 3, 8, 6, 9, 7, 10]},
        index=idx)


def test_rank_cross_sectional(df):
    r = op.rank(df)
    # first row: A=0, B=10, C=2 -> ranks 1/3, 3/3, 2/3
    assert r.iloc[0].tolist() == pytest.approx([1 / 3, 1.0, 2 / 3])


def test_delay_and_delta(df):
    assert op.delay(df, 2).iloc[2]["A"] == 0.0
    assert op.delta(df, 3).iloc[3]["A"] == 3.0
    # non-integer days are floored
    assert op.delta(df, 3.9).iloc[3]["A"] == 3.0


def test_ts_min_max(df):
    assert op.ts_min(df, 3).iloc[2]["C"] == 1.0
    assert op.ts_max(df, 3).iloc[2]["C"] == 5.0


def test_ts_argmax(df):
    # C window rows 0-2 = [2, 5, 1]; max at position 2 (1-based)
    assert op.ts_argmax(df, 3).iloc[2]["C"] == 2.0
    assert np.isnan(op.ts_argmax(df, 3).iloc[1]["C"])


def test_ts_rank(df):
    # C window rows 0-4 = [2, 5, 1, 4, 3]; last value 3 is 3rd smallest
    assert op.ts_rank(df, 5).iloc[4]["C"] == pytest.approx(3 / 5)


def test_decay_linear(df):
    # A window [0, 1, 2]; weights [1, 2, 3] / 6
    expected = (0 * 1 + 1 * 2 + 2 * 3) / 6
    assert op.decay_linear(df, 3).iloc[2]["A"] == pytest.approx(expected)


def test_stddev_sum_product(df):
    assert op.stddev(df, 3).iloc[2]["A"] == pytest.approx(1.0)
    assert op.ts_sum(df, 3).iloc[2]["A"] == 3.0
    assert op.product(df, 3).iloc[2]["C"] == pytest.approx(10.0)


def test_scale(df):
    s = op.scale(df - 5.0)
    assert s.abs().sum(axis=1).iloc[0] == pytest.approx(1.0)


def test_signedpower():
    x = pd.DataFrame({"A": [-4.0, 4.0]})
    out = op.signedpower(x, 0.5)
    assert out["A"].tolist() == pytest.approx([-2.0, 2.0])


def test_where(df):
    out = op.where(df > 4, df, -1.0)
    assert out.iloc[0]["A"] == -1.0
    assert out.iloc[0]["B"] == 10.0


def test_indneutralize(df):
    groups = pd.Series({"A": "g1", "B": "g1", "C": "g2"})
    out = op.indneutralize(df, groups)
    # group g1 = {A, B}: demeaned values sum to zero
    assert (out["A"] + out["B"]).abs().max() == pytest.approx(0.0)
    # group g2 = {C} alone: demeaned to zero
    assert out["C"].abs().max() == pytest.approx(0.0)


def test_correlation_matches_pandas(df):
    ours = op.correlation(df, df * -1, 5)
    assert ours.iloc[-1]["A"] == pytest.approx(-1.0)
