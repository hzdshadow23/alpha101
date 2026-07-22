"""All 101 formulaic alphas from Kakushadze (2016), "101 Formulaic Alphas".

Each function takes an `Inputs` bundle (see data.py) and returns a wide
DataFrame signal (dates x tickers). The formulas are transcribed 1:1 from
Appendix A.1 of the paper; the original expression is quoted in each
docstring. Non-integer day arguments are floored (paper, Appendix A.2).

Conventions:
  - `sum` in the paper is `ts_sum` here (time-series sum).
  - `min(x, y)` / `max(x, y)` with two array arguments are elementwise
    (`elem_min` / `elem_max`); with (x, d) they are ts_min / ts_max.
  - Boolean sub-expressions are cast to float before further arithmetic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Inputs
from .operators import (
    correlation, covariance, decay_linear, delay, delta, elem_max, elem_min,
    indneutralize, log, product, rank, scale, sign, signedpower, stddev,
    ts_argmax, ts_argmin, ts_max, ts_mean, ts_min, ts_rank, ts_sum, where,
)


def alpha001(d: Inputs):
    """(rank(Ts_ArgMax(SignedPower(((returns < 0) ? stddev(returns, 20) :
    close), 2.), 5)) - 0.5)"""
    inner = where(d.returns < 0, stddev(d.returns, 20), d.close)
    return rank(ts_argmax(signedpower(inner, 2.0), 5)) - 0.5


def alpha002(d: Inputs):
    """(-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) /
    open)), 6))"""
    return -1 * correlation(rank(delta(log(d.volume), 2)),
                            rank((d.close - d.open) / d.open), 6)


def alpha003(d: Inputs):
    """(-1 * correlation(rank(open), rank(volume), 10))"""
    return -1 * correlation(rank(d.open), rank(d.volume), 10)


def alpha004(d: Inputs):
    """(-1 * Ts_Rank(rank(low), 9))"""
    return -1 * ts_rank(rank(d.low), 9)


def alpha005(d: Inputs):
    """(rank((open - (sum(vwap, 10) / 10))) * (-1 * abs(rank((close -
    vwap)))))"""
    return rank(d.open - ts_sum(d.vwap, 10) / 10) * (-1 * rank(d.close - d.vwap).abs())


def alpha006(d: Inputs):
    """(-1 * correlation(open, volume, 10))"""
    return -1 * correlation(d.open, d.volume, 10)


def alpha007(d: Inputs):
    """((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 60)) *
    sign(delta(close, 7))) : (-1 * 1))"""
    return where(d.adv(20) < d.volume,
                 -1 * ts_rank(delta(d.close, 7).abs(), 60) * sign(delta(d.close, 7)),
                 -1.0)


def alpha008(d: Inputs):
    """(-1 * rank(((sum(open, 5) * sum(returns, 5)) - delay((sum(open, 5) *
    sum(returns, 5)), 10))))"""
    x = ts_sum(d.open, 5) * ts_sum(d.returns, 5)
    return -1 * rank(x - delay(x, 10))


def alpha009(d: Inputs):
    """((0 < ts_min(delta(close, 1), 5)) ? delta(close, 1) :
    ((ts_max(delta(close, 1), 5) < 0) ? delta(close, 1) : (-1 * delta(close,
    1))))"""
    dc = delta(d.close, 1)
    return where(0 < ts_min(dc, 5), dc, where(ts_max(dc, 5) < 0, dc, -1 * dc))


def alpha010(d: Inputs):
    """rank(((0 < ts_min(delta(close, 1), 4)) ? delta(close, 1) :
    ((ts_max(delta(close, 1), 4) < 0) ? delta(close, 1) : (-1 * delta(close,
    1)))))"""
    dc = delta(d.close, 1)
    return rank(where(0 < ts_min(dc, 4), dc, where(ts_max(dc, 4) < 0, dc, -1 * dc)))


def alpha011(d: Inputs):
    """((rank(ts_max((vwap - close), 3)) + rank(ts_min((vwap - close), 3))) *
    rank(delta(volume, 3)))"""
    x = d.vwap - d.close
    return (rank(ts_max(x, 3)) + rank(ts_min(x, 3))) * rank(delta(d.volume, 3))


def alpha012(d: Inputs):
    """(sign(delta(volume, 1)) * (-1 * delta(close, 1)))"""
    return sign(delta(d.volume, 1)) * (-1 * delta(d.close, 1))


def alpha013(d: Inputs):
    """(-1 * rank(covariance(rank(close), rank(volume), 5)))"""
    return -1 * rank(covariance(rank(d.close), rank(d.volume), 5))


def alpha014(d: Inputs):
    """((-1 * rank(delta(returns, 3))) * correlation(open, volume, 10))"""
    return -1 * rank(delta(d.returns, 3)) * correlation(d.open, d.volume, 10)


def alpha015(d: Inputs):
    """(-1 * sum(rank(correlation(rank(high), rank(volume), 3)), 3))"""
    return -1 * ts_sum(rank(correlation(rank(d.high), rank(d.volume), 3)), 3)


def alpha016(d: Inputs):
    """(-1 * rank(covariance(rank(high), rank(volume), 5)))"""
    return -1 * rank(covariance(rank(d.high), rank(d.volume), 5))


def alpha017(d: Inputs):
    """(((-1 * rank(ts_rank(close, 10))) * rank(delta(delta(close, 1), 1))) *
    rank(ts_rank((volume / adv20), 5)))"""
    return (-1 * rank(ts_rank(d.close, 10))
            * rank(delta(delta(d.close, 1), 1))
            * rank(ts_rank(d.volume / d.adv(20), 5)))


def alpha018(d: Inputs):
    """(-1 * rank(((stddev(abs((close - open)), 5) + (close - open)) +
    correlation(close, open, 10))))"""
    co = d.close - d.open
    return -1 * rank(stddev(co.abs(), 5) + co + correlation(d.close, d.open, 10))


def alpha019(d: Inputs):
    """((-1 * sign(((close - delay(close, 7)) + delta(close, 7)))) * (1 +
    rank((1 + sum(returns, 250)))))"""
    return (-1 * sign((d.close - delay(d.close, 7)) + delta(d.close, 7))
            * (1 + rank(1 + ts_sum(d.returns, 250))))


def alpha020(d: Inputs):
    """(((-1 * rank((open - delay(high, 1)))) * rank((open - delay(close,
    1)))) * rank((open - delay(low, 1))))"""
    return (-1 * rank(d.open - delay(d.high, 1))
            * rank(d.open - delay(d.close, 1))
            * rank(d.open - delay(d.low, 1)))


def alpha021(d: Inputs):
    """((((sum(close, 8) / 8) + stddev(close, 8)) < (sum(close, 2) / 2)) ?
    (-1 * 1) : (((sum(close, 2) / 2) < ((sum(close, 8) / 8) - stddev(close,
    8))) ? 1 : (((1 < (volume / adv20)) || ((volume / adv20) == 1)) ? 1 :
    (-1 * 1))))"""
    m8, s8 = ts_mean(d.close, 8), stddev(d.close, 8)
    m2 = ts_mean(d.close, 2)
    vr = d.volume / d.adv(20)
    return where(m8 + s8 < m2, -1.0,
                 where(m2 < m8 - s8, 1.0, where(vr >= 1, 1.0, -1.0)))


def alpha022(d: Inputs):
    """(-1 * (delta(correlation(high, volume, 5), 5) * rank(stddev(close,
    20))))"""
    return -1 * delta(correlation(d.high, d.volume, 5), 5) * rank(stddev(d.close, 20))


def alpha023(d: Inputs):
    """(((sum(high, 20) / 20) < high) ? (-1 * delta(high, 2)) : 0)"""
    return where(ts_mean(d.high, 20) < d.high, -1 * delta(d.high, 2), 0.0)


def alpha024(d: Inputs):
    """((((delta((sum(close, 100) / 100), 100) / delay(close, 100)) < 0.05) ||
    ((delta((sum(close, 100) / 100), 100) / delay(close, 100)) == 0.05)) ?
    (-1 * (close - ts_min(close, 100))) : (-1 * delta(close, 3)))"""
    chg = delta(ts_mean(d.close, 100), 100) / delay(d.close, 100)
    return where(chg <= 0.05,
                 -1 * (d.close - ts_min(d.close, 100)),
                 -1 * delta(d.close, 3))


def alpha025(d: Inputs):
    """rank(((((-1 * returns) * adv20) * vwap) * (high - close)))"""
    return rank(-1 * d.returns * d.adv(20) * d.vwap * (d.high - d.close))


def alpha026(d: Inputs):
    """(-1 * ts_max(correlation(ts_rank(volume, 5), ts_rank(high, 5), 5), 3))"""
    return -1 * ts_max(correlation(ts_rank(d.volume, 5), ts_rank(d.high, 5), 5), 3)


def alpha027(d: Inputs):
    """((0.5 < rank((sum(correlation(rank(volume), rank(vwap), 6), 2) / 2.0)))
    ? (-1 * 1) : 1)"""
    x = rank(ts_sum(correlation(rank(d.volume), rank(d.vwap), 6), 2) / 2.0)
    return where(0.5 < x, -1.0, 1.0)


def alpha028(d: Inputs):
    """scale(((correlation(adv20, low, 5) + ((high + low) / 2)) - close))"""
    return scale(correlation(d.adv(20), d.low, 5) + (d.high + d.low) / 2 - d.close)


def alpha029(d: Inputs):
    """(min(product(rank(rank(scale(log(sum(ts_min(rank(rank((-1 *
    rank(delta((close - 1), 5))))), 2), 1))))), 1), 5) + ts_rank(delay((-1 *
    returns), 6), 5))"""
    inner = ts_sum(ts_min(rank(rank(-1 * rank(delta(d.close - 1, 5)))), 2), 1)
    left = ts_min(product(rank(rank(scale(log(inner)))), 1), 5)
    return left + ts_rank(delay(-1 * d.returns, 6), 5)


def alpha030(d: Inputs):
    """(((1.0 - rank(((sign((close - delay(close, 1))) + sign((delay(close, 1)
    - delay(close, 2)))) + sign((delay(close, 2) - delay(close, 3)))))) *
    sum(volume, 5)) / sum(volume, 20))"""
    signs = (sign(d.close - delay(d.close, 1))
             + sign(delay(d.close, 1) - delay(d.close, 2))
             + sign(delay(d.close, 2) - delay(d.close, 3)))
    return (1.0 - rank(signs)) * ts_sum(d.volume, 5) / ts_sum(d.volume, 20)


def alpha031(d: Inputs):
    """((rank(rank(rank(decay_linear((-1 * rank(rank(delta(close, 10)))),
    10)))) + rank((-1 * delta(close, 3)))) + sign(scale(correlation(adv20,
    low, 12))))"""
    return (rank(rank(rank(decay_linear(-1 * rank(rank(delta(d.close, 10))), 10))))
            + rank(-1 * delta(d.close, 3))
            + sign(scale(correlation(d.adv(20), d.low, 12))))


def alpha032(d: Inputs):
    """(scale(((sum(close, 7) / 7) - close)) + (20 * scale(correlation(vwap,
    delay(close, 5), 230))))"""
    return (scale(ts_mean(d.close, 7) - d.close)
            + 20 * scale(correlation(d.vwap, delay(d.close, 5), 230)))


def alpha033(d: Inputs):
    """rank((-1 * ((1 - (open / close))^1)))"""
    return rank(-1 * (1 - d.open / d.close))


def alpha034(d: Inputs):
    """rank(((1 - rank((stddev(returns, 2) / stddev(returns, 5)))) + (1 -
    rank(delta(close, 1)))))"""
    return rank((1 - rank(stddev(d.returns, 2) / stddev(d.returns, 5)))
                + (1 - rank(delta(d.close, 1))))


def alpha035(d: Inputs):
    """((Ts_Rank(volume, 32) * (1 - Ts_Rank(((close + high) - low), 16))) *
    (1 - Ts_Rank(returns, 32)))"""
    return (ts_rank(d.volume, 32)
            * (1 - ts_rank(d.close + d.high - d.low, 16))
            * (1 - ts_rank(d.returns, 32)))


def alpha036(d: Inputs):
    """(((((2.21 * rank(correlation((close - open), delay(volume, 1), 15))) +
    (0.7 * rank((open - close)))) + (0.73 * rank(Ts_Rank(delay((-1 *
    returns), 6), 5)))) + rank(abs(correlation(vwap, adv20, 6)))) + (0.6 *
    rank((((sum(close, 200) / 200) - open) * (close - open)))))"""
    return (2.21 * rank(correlation(d.close - d.open, delay(d.volume, 1), 15))
            + 0.7 * rank(d.open - d.close)
            + 0.73 * rank(ts_rank(delay(-1 * d.returns, 6), 5))
            + rank(correlation(d.vwap, d.adv(20), 6).abs())
            + 0.6 * rank((ts_mean(d.close, 200) - d.open) * (d.close - d.open)))


def alpha037(d: Inputs):
    """(rank(correlation(delay((open - close), 1), close, 200)) + rank((open -
    close)))"""
    return rank(correlation(delay(d.open - d.close, 1), d.close, 200)) + rank(d.open - d.close)


def alpha038(d: Inputs):
    """((-1 * rank(Ts_Rank(close, 10))) * rank((close / open)))"""
    return -1 * rank(ts_rank(d.close, 10)) * rank(d.close / d.open)


def alpha039(d: Inputs):
    """((-1 * rank((delta(close, 7) * (1 - rank(decay_linear((volume / adv20),
    9)))))) * (1 + rank(sum(returns, 250))))"""
    return (-1 * rank(delta(d.close, 7) * (1 - rank(decay_linear(d.volume / d.adv(20), 9))))
            * (1 + rank(ts_sum(d.returns, 250))))


def alpha040(d: Inputs):
    """((-1 * rank(stddev(high, 10))) * correlation(high, volume, 10))"""
    return -1 * rank(stddev(d.high, 10)) * correlation(d.high, d.volume, 10)


def alpha041(d: Inputs):
    """(((high * low)^0.5) - vwap)"""
    return (d.high * d.low) ** 0.5 - d.vwap


def alpha042(d: Inputs):
    """(rank((vwap - close)) / rank((vwap + close)))"""
    return rank(d.vwap - d.close) / rank(d.vwap + d.close)


def alpha043(d: Inputs):
    """(ts_rank((volume / adv20), 20) * ts_rank((-1 * delta(close, 7)), 8))"""
    return ts_rank(d.volume / d.adv(20), 20) * ts_rank(-1 * delta(d.close, 7), 8)


def alpha044(d: Inputs):
    """(-1 * correlation(high, rank(volume), 5))"""
    return -1 * correlation(d.high, rank(d.volume), 5)


def alpha045(d: Inputs):
    """(-1 * ((rank((sum(delay(close, 5), 20) / 20)) * correlation(close,
    volume, 2)) * rank(correlation(sum(close, 5), sum(close, 20), 2))))"""
    return -1 * (rank(ts_mean(delay(d.close, 5), 20))
                 * correlation(d.close, d.volume, 2)
                 * rank(correlation(ts_sum(d.close, 5), ts_sum(d.close, 20), 2)))


def alpha046(d: Inputs):
    """((0.25 < (((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close,
    10) - close) / 10))) ? (-1 * 1) : (((((delay(close, 20) - delay(close,
    10)) / 10) - ((delay(close, 10) - close) / 10)) < 0) ? 1 : ((-1 * 1) *
    (close - delay(close, 1)))))"""
    x = ((delay(d.close, 20) - delay(d.close, 10)) / 10
         - (delay(d.close, 10) - d.close) / 10)
    return where(0.25 < x, -1.0, where(x < 0, 1.0, -1 * (d.close - delay(d.close, 1))))


def alpha047(d: Inputs):
    """((((rank((1 / close)) * volume) / adv20) * ((high * rank((high -
    close))) / (sum(high, 5) / 5))) - rank((vwap - delay(vwap, 5))))"""
    return ((rank(1 / d.close) * d.volume / d.adv(20))
            * (d.high * rank(d.high - d.close) / ts_mean(d.high, 5))
            - rank(d.vwap - delay(d.vwap, 5)))


def alpha048(d: Inputs):
    """(indneutralize(((correlation(delta(close, 1), delta(delay(close, 1),
    1), 250) * delta(close, 1)) / close), IndClass.subindustry) /
    sum(((delta(close, 1) / delay(close, 1))^2), 250))"""
    num = indneutralize(
        correlation(delta(d.close, 1), delta(delay(d.close, 1), 1), 250)
        * delta(d.close, 1) / d.close,
        d.subindustry)
    return num / ts_sum((delta(d.close, 1) / delay(d.close, 1)) ** 2, 250)


def alpha049(d: Inputs):
    """(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) -
    close) / 10)) < (-1 * 0.1)) ? 1 : ((-1 * 1) * (close - delay(close, 1))))"""
    x = ((delay(d.close, 20) - delay(d.close, 10)) / 10
         - (delay(d.close, 10) - d.close) / 10)
    return where(x < -0.1, 1.0, -1 * (d.close - delay(d.close, 1)))


def alpha050(d: Inputs):
    """(-1 * ts_max(rank(correlation(rank(volume), rank(vwap), 5)), 5))"""
    return -1 * ts_max(rank(correlation(rank(d.volume), rank(d.vwap), 5)), 5)


def alpha051(d: Inputs):
    """(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) -
    close) / 10)) < (-1 * 0.05)) ? 1 : ((-1 * 1) * (close - delay(close,
    1))))"""
    x = ((delay(d.close, 20) - delay(d.close, 10)) / 10
         - (delay(d.close, 10) - d.close) / 10)
    return where(x < -0.05, 1.0, -1 * (d.close - delay(d.close, 1)))


def alpha052(d: Inputs):
    """((((-1 * ts_min(low, 5)) + delay(ts_min(low, 5), 5)) *
    rank(((sum(returns, 240) - sum(returns, 20)) / 220))) * ts_rank(volume,
    5))"""
    ml = ts_min(d.low, 5)
    return ((-1 * ml + delay(ml, 5))
            * rank((ts_sum(d.returns, 240) - ts_sum(d.returns, 20)) / 220)
            * ts_rank(d.volume, 5))


def alpha053(d: Inputs):
    """(-1 * delta((((close - low) - (high - close)) / (close - low)), 9))"""
    return -1 * delta(((d.close - d.low) - (d.high - d.close)) / (d.close - d.low), 9)


def alpha054(d: Inputs):
    """((-1 * ((low - close) * (open^5))) / ((low - high) * (close^5)))"""
    return (-1 * (d.low - d.close) * d.open ** 5) / ((d.low - d.high) * d.close ** 5)


def alpha055(d: Inputs):
    """(-1 * correlation(rank(((close - ts_min(low, 12)) / (ts_max(high, 12) -
    ts_min(low, 12)))), rank(volume), 6))"""
    stoch = (d.close - ts_min(d.low, 12)) / (ts_max(d.high, 12) - ts_min(d.low, 12))
    return -1 * correlation(rank(stoch), rank(d.volume), 6)


def alpha056(d: Inputs):
    """(0 - (1 * (rank((sum(returns, 10) / sum(sum(returns, 2), 3))) *
    rank((returns * cap)))))"""
    return 0 - (rank(ts_sum(d.returns, 10) / ts_sum(ts_sum(d.returns, 2), 3))
                * rank(d.returns * d.cap))


def alpha057(d: Inputs):
    """(0 - (1 * ((close - vwap) / decay_linear(rank(ts_argmax(close, 30)),
    2))))"""
    return 0 - (d.close - d.vwap) / decay_linear(rank(ts_argmax(d.close, 30)), 2)


def alpha058(d: Inputs):
    """(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(vwap,
    IndClass.sector), volume, 3.92795), 7.89291), 5.50322))"""
    return -1 * ts_rank(decay_linear(
        correlation(indneutralize(d.vwap, d.sector), d.volume, 3.92795),
        7.89291), 5.50322)


def alpha059(d: Inputs):
    """(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(((vwap * 0.728317)
    + (vwap * (1 - 0.728317))), IndClass.industry), volume, 4.25197),
    16.2289), 8.19648))"""
    x = d.vwap * 0.728317 + d.vwap * (1 - 0.728317)
    return -1 * ts_rank(decay_linear(
        correlation(indneutralize(x, d.industry), d.volume, 4.25197),
        16.2289), 8.19648)


def alpha060(d: Inputs):
    """(0 - (1 * ((2 * scale(rank(((((close - low) - (high - close)) / (high -
    low)) * volume)))) - scale(rank(ts_argmax(close, 10))))))"""
    x = ((d.close - d.low) - (d.high - d.close)) / (d.high - d.low) * d.volume
    return 0 - (2 * scale(rank(x)) - scale(rank(ts_argmax(d.close, 10))))


def alpha061(d: Inputs):
    """(rank((vwap - ts_min(vwap, 16.1219))) < rank(correlation(vwap, adv180,
    17.9282)))"""
    return (rank(d.vwap - ts_min(d.vwap, 16.1219))
            < rank(correlation(d.vwap, d.adv(180), 17.9282))).astype(float)


def alpha062(d: Inputs):
    """((rank(correlation(vwap, sum(adv20, 22.4101), 9.91009)) <
    rank(((rank(open) + rank(open)) < (rank(((high + low) / 2)) +
    rank(high))))) * -1)"""
    inner = ((rank(d.open) + rank(d.open))
             < (rank((d.high + d.low) / 2) + rank(d.high))).astype(float)
    return (rank(correlation(d.vwap, ts_sum(d.adv(20), 22.4101), 9.91009))
            < rank(inner)).astype(float) * -1


def alpha063(d: Inputs):
    """((rank(decay_linear(delta(IndNeutralize(close, IndClass.industry),
    2.25164), 8.22237)) - rank(decay_linear(correlation(((vwap * 0.318108) +
    (open * (1 - 0.318108))), sum(adv180, 37.2467), 13.557), 12.2883))) * -1)"""
    return (rank(decay_linear(delta(indneutralize(d.close, d.industry), 2.25164), 8.22237))
            - rank(decay_linear(correlation(
                d.vwap * 0.318108 + d.open * (1 - 0.318108),
                ts_sum(d.adv(180), 37.2467), 13.557), 12.2883))) * -1


def alpha064(d: Inputs):
    """((rank(correlation(sum(((open * 0.178404) + (low * (1 - 0.178404))),
    12.7054), sum(adv120, 12.7054), 16.6208)) < rank(delta(((((high + low) /
    2) * 0.178404) + (vwap * (1 - 0.178404))), 3.69741))) * -1)"""
    return (rank(correlation(
                ts_sum(d.open * 0.178404 + d.low * (1 - 0.178404), 12.7054),
                ts_sum(d.adv(120), 12.7054), 16.6208))
            < rank(delta((d.high + d.low) / 2 * 0.178404
                         + d.vwap * (1 - 0.178404), 3.69741))
            ).astype(float) * -1


def alpha065(d: Inputs):
    """((rank(correlation(((open * 0.00817205) + (vwap * (1 - 0.00817205))),
    sum(adv60, 8.6911), 6.40374)) < rank((open - ts_min(open, 13.635)))) *
    -1)"""
    return (rank(correlation(d.open * 0.00817205 + d.vwap * (1 - 0.00817205),
                             ts_sum(d.adv(60), 8.6911), 6.40374))
            < rank(d.open - ts_min(d.open, 13.635))).astype(float) * -1


def alpha066(d: Inputs):
    """((rank(decay_linear(delta(vwap, 3.51013), 7.23052)) +
    Ts_Rank(decay_linear(((((low * 0.96633) + (low * (1 - 0.96633))) - vwap)
    / (open - ((high + low) / 2))), 11.4157), 6.72611)) * -1)"""
    x = (d.low * 0.96633 + d.low * (1 - 0.96633) - d.vwap) / (d.open - (d.high + d.low) / 2)
    return (rank(decay_linear(delta(d.vwap, 3.51013), 7.23052))
            + ts_rank(decay_linear(x, 11.4157), 6.72611)) * -1


def alpha067(d: Inputs):
    """((rank((high - ts_min(high, 2.14593)))^rank(correlation(
    IndNeutralize(vwap, IndClass.sector), IndNeutralize(adv20,
    IndClass.subindustry), 6.02936))) * -1)"""
    return (rank(d.high - ts_min(d.high, 2.14593))
            ** rank(correlation(indneutralize(d.vwap, d.sector),
                                indneutralize(d.adv(20), d.subindustry),
                                6.02936))) * -1


def alpha068(d: Inputs):
    """((Ts_Rank(correlation(rank(high), rank(adv15), 8.91644), 13.9333) <
    rank(delta(((close * 0.518371) + (low * (1 - 0.518371))), 1.06157))) *
    -1)"""
    return (ts_rank(correlation(rank(d.high), rank(d.adv(15)), 8.91644), 13.9333)
            < rank(delta(d.close * 0.518371 + d.low * (1 - 0.518371), 1.06157))
            ).astype(float) * -1


def alpha069(d: Inputs):
    """((rank(ts_max(delta(IndNeutralize(vwap, IndClass.industry), 2.72412),
    4.79344))^Ts_Rank(correlation(((close * 0.490655) + (vwap * (1 -
    0.490655))), adv20, 4.92416), 9.0615)) * -1)"""
    return (rank(ts_max(delta(indneutralize(d.vwap, d.industry), 2.72412), 4.79344))
            ** ts_rank(correlation(d.close * 0.490655 + d.vwap * (1 - 0.490655),
                                   d.adv(20), 4.92416), 9.0615)) * -1


def alpha070(d: Inputs):
    """((rank(delta(vwap, 1.29456))^Ts_Rank(correlation(IndNeutralize(close,
    IndClass.industry), adv50, 17.8256), 17.9171)) * -1)"""
    return (rank(delta(d.vwap, 1.29456))
            ** ts_rank(correlation(indneutralize(d.close, d.industry),
                                   d.adv(50), 17.8256), 17.9171)) * -1


def alpha071(d: Inputs):
    """max(Ts_Rank(decay_linear(correlation(Ts_Rank(close, 3.43976),
    Ts_Rank(adv180, 12.0647), 18.0175), 4.20501), 15.6948),
    Ts_Rank(decay_linear((rank(((low + open) - (vwap + vwap)))^2), 16.4662),
    4.4388))"""
    a = ts_rank(decay_linear(correlation(ts_rank(d.close, 3.43976),
                                         ts_rank(d.adv(180), 12.0647),
                                         18.0175), 4.20501), 15.6948)
    b = ts_rank(decay_linear(rank((d.low + d.open) - (d.vwap + d.vwap)) ** 2,
                             16.4662), 4.4388)
    return elem_max(a, b)


def alpha072(d: Inputs):
    """(rank(decay_linear(correlation(((high + low) / 2), adv40, 8.93345),
    10.1519)) / rank(decay_linear(correlation(Ts_Rank(vwap, 3.72469),
    Ts_Rank(volume, 18.5188), 6.86671), 2.95011)))"""
    return (rank(decay_linear(correlation((d.high + d.low) / 2, d.adv(40), 8.93345), 10.1519))
            / rank(decay_linear(correlation(ts_rank(d.vwap, 3.72469),
                                            ts_rank(d.volume, 18.5188),
                                            6.86671), 2.95011)))


def alpha073(d: Inputs):
    """(max(rank(decay_linear(delta(vwap, 4.72775), 2.91864)),
    Ts_Rank(decay_linear(((delta(((open * 0.147155) + (low * (1 -
    0.147155))), 2.03608) / ((open * 0.147155) + (low * (1 - 0.147155)))) *
    -1), 3.33829), 16.7411)) * -1)"""
    mix = d.open * 0.147155 + d.low * (1 - 0.147155)
    a = rank(decay_linear(delta(d.vwap, 4.72775), 2.91864))
    b = ts_rank(decay_linear(delta(mix, 2.03608) / mix * -1, 3.33829), 16.7411)
    return elem_max(a, b) * -1


def alpha074(d: Inputs):
    """((rank(correlation(close, sum(adv30, 37.4843), 15.1365)) <
    rank(correlation(rank(((high * 0.0261661) + (vwap * (1 - 0.0261661)))),
    rank(volume), 11.4791))) * -1)"""
    return (rank(correlation(d.close, ts_sum(d.adv(30), 37.4843), 15.1365))
            < rank(correlation(rank(d.high * 0.0261661 + d.vwap * (1 - 0.0261661)),
                               rank(d.volume), 11.4791))).astype(float) * -1


def alpha075(d: Inputs):
    """(rank(correlation(vwap, volume, 4.24304)) < rank(correlation(rank(low),
    rank(adv50), 12.4413)))"""
    return (rank(correlation(d.vwap, d.volume, 4.24304))
            < rank(correlation(rank(d.low), rank(d.adv(50)), 12.4413))).astype(float)


def alpha076(d: Inputs):
    """(max(rank(decay_linear(delta(vwap, 1.24383), 11.8259)),
    Ts_Rank(decay_linear(Ts_Rank(correlation(IndNeutralize(low,
    IndClass.sector), adv81, 8.14941), 19.569), 17.1543), 19.383)) * -1)"""
    a = rank(decay_linear(delta(d.vwap, 1.24383), 11.8259))
    b = ts_rank(decay_linear(ts_rank(
        correlation(indneutralize(d.low, d.sector), d.adv(81), 8.14941),
        19.569), 17.1543), 19.383)
    return elem_max(a, b) * -1


def alpha077(d: Inputs):
    """min(rank(decay_linear(((((high + low) / 2) + high) - (vwap + high)),
    20.0451)), rank(decay_linear(correlation(((high + low) / 2), adv40,
    3.1614), 5.64125)))"""
    a = rank(decay_linear((d.high + d.low) / 2 + d.high - (d.vwap + d.high), 20.0451))
    b = rank(decay_linear(correlation((d.high + d.low) / 2, d.adv(40), 3.1614), 5.64125))
    return elem_min(a, b)


def alpha078(d: Inputs):
    """(rank(correlation(sum(((low * 0.352233) + (vwap * (1 - 0.352233))),
    19.7428), sum(adv40, 19.7428), 6.83313))^rank(correlation(rank(vwap),
    rank(volume), 5.77492)))"""
    return (rank(correlation(ts_sum(d.low * 0.352233 + d.vwap * (1 - 0.352233), 19.7428),
                             ts_sum(d.adv(40), 19.7428), 6.83313))
            ** rank(correlation(rank(d.vwap), rank(d.volume), 5.77492)))


def alpha079(d: Inputs):
    """(rank(delta(IndNeutralize(((close * 0.60733) + (open * (1 - 0.60733))),
    IndClass.sector), 1.23438)) < rank(correlation(Ts_Rank(vwap, 3.60973),
    Ts_Rank(adv150, 9.18637), 14.6644)))"""
    return (rank(delta(indneutralize(d.close * 0.60733 + d.open * (1 - 0.60733),
                                     d.sector), 1.23438))
            < rank(correlation(ts_rank(d.vwap, 3.60973),
                               ts_rank(d.adv(150), 9.18637), 14.6644))).astype(float)


def alpha080(d: Inputs):
    """((rank(Sign(delta(IndNeutralize(((open * 0.868128) + (high * (1 -
    0.868128))), IndClass.industry), 4.04545)))^Ts_Rank(correlation(high,
    adv10, 5.11456), 5.53756)) * -1)"""
    return (rank(sign(delta(indneutralize(d.open * 0.868128 + d.high * (1 - 0.868128),
                                          d.industry), 4.04545)))
            ** ts_rank(correlation(d.high, d.adv(10), 5.11456), 5.53756)) * -1


def alpha081(d: Inputs):
    """((rank(Log(product(rank((rank(correlation(vwap, sum(adv10, 49.6054),
    8.47743))^4)), 14.9655))) < rank(correlation(rank(vwap), rank(volume),
    5.07914))) * -1)"""
    return (rank(log(product(rank(rank(correlation(
                d.vwap, ts_sum(d.adv(10), 49.6054), 8.47743)) ** 4), 14.9655)))
            < rank(correlation(rank(d.vwap), rank(d.volume), 5.07914))
            ).astype(float) * -1


def alpha082(d: Inputs):
    """(min(rank(decay_linear(delta(open, 1.46063), 14.8717)),
    Ts_Rank(decay_linear(correlation(IndNeutralize(volume, IndClass.sector),
    ((open * 0.634196) + (open * (1 - 0.634196))), 17.4842), 6.92131),
    13.4283)) * -1)"""
    a = rank(decay_linear(delta(d.open, 1.46063), 14.8717))
    b = ts_rank(decay_linear(correlation(
        indneutralize(d.volume, d.sector),
        d.open * 0.634196 + d.open * (1 - 0.634196), 17.4842), 6.92131), 13.4283)
    return elem_min(a, b) * -1


def alpha083(d: Inputs):
    """((rank(delay(((high - low) / (sum(close, 5) / 5)), 2)) *
    rank(rank(volume))) / (((high - low) / (sum(close, 5) / 5)) / (vwap -
    close)))"""
    x = (d.high - d.low) / ts_mean(d.close, 5)
    return rank(delay(x, 2)) * rank(rank(d.volume)) / (x / (d.vwap - d.close))


def alpha084(d: Inputs):
    """SignedPower(Ts_Rank((vwap - ts_max(vwap, 15.3217)), 20.7127),
    delta(close, 4.96796))"""
    return signedpower(ts_rank(d.vwap - ts_max(d.vwap, 15.3217), 20.7127),
                       delta(d.close, 4.96796))


def alpha085(d: Inputs):
    """(rank(correlation(((high * 0.876703) + (close * (1 - 0.876703))),
    adv30, 9.61331))^rank(correlation(Ts_Rank(((high + low) / 2), 3.70596),
    Ts_Rank(volume, 10.1595), 7.11408)))"""
    return (rank(correlation(d.high * 0.876703 + d.close * (1 - 0.876703),
                             d.adv(30), 9.61331))
            ** rank(correlation(ts_rank((d.high + d.low) / 2, 3.70596),
                                ts_rank(d.volume, 10.1595), 7.11408)))


def alpha086(d: Inputs):
    """((Ts_Rank(correlation(close, sum(adv20, 14.7444), 6.00049), 20.4195) <
    rank(((open + close) - (vwap + open)))) * -1)"""
    return (ts_rank(correlation(d.close, ts_sum(d.adv(20), 14.7444), 6.00049), 20.4195)
            < rank((d.open + d.close) - (d.vwap + d.open))).astype(float) * -1


def alpha087(d: Inputs):
    """(max(rank(decay_linear(delta(((close * 0.369701) + (vwap * (1 -
    0.369701))), 1.91233), 2.65461)),
    Ts_Rank(decay_linear(abs(correlation(IndNeutralize(adv81,
    IndClass.industry), close, 13.4132)), 4.89768), 14.4535)) * -1)"""
    a = rank(decay_linear(delta(d.close * 0.369701 + d.vwap * (1 - 0.369701),
                                1.91233), 2.65461))
    b = ts_rank(decay_linear(correlation(
        indneutralize(d.adv(81), d.industry), d.close, 13.4132).abs(),
        4.89768), 14.4535)
    return elem_max(a, b) * -1


def alpha088(d: Inputs):
    """min(rank(decay_linear(((rank(open) + rank(low)) - (rank(high) +
    rank(close))), 8.06882)), Ts_Rank(decay_linear(correlation(Ts_Rank(close,
    8.44728), Ts_Rank(adv60, 20.6966), 8.01266), 6.65053), 2.61957))"""
    a = rank(decay_linear((rank(d.open) + rank(d.low))
                          - (rank(d.high) + rank(d.close)), 8.06882))
    b = ts_rank(decay_linear(correlation(ts_rank(d.close, 8.44728),
                                         ts_rank(d.adv(60), 20.6966),
                                         8.01266), 6.65053), 2.61957)
    return elem_min(a, b)


def alpha089(d: Inputs):
    """(Ts_Rank(decay_linear(correlation(((low * 0.967285) + (low * (1 -
    0.967285))), adv10, 6.94279), 5.51607), 3.79744) -
    Ts_Rank(decay_linear(delta(IndNeutralize(vwap, IndClass.industry),
    3.48158), 10.1466), 15.3012))"""
    a = ts_rank(decay_linear(correlation(
        d.low * 0.967285 + d.low * (1 - 0.967285), d.adv(10), 6.94279),
        5.51607), 3.79744)
    b = ts_rank(decay_linear(delta(indneutralize(d.vwap, d.industry), 3.48158),
                             10.1466), 15.3012)
    return a - b


def alpha090(d: Inputs):
    """((rank((close - ts_max(close, 4.66719)))^Ts_Rank(correlation(
    IndNeutralize(adv40, IndClass.subindustry), low, 5.38375), 3.21856)) *
    -1)"""
    return (rank(d.close - ts_max(d.close, 4.66719))
            ** ts_rank(correlation(indneutralize(d.adv(40), d.subindustry),
                                   d.low, 5.38375), 3.21856)) * -1


def alpha091(d: Inputs):
    """((Ts_Rank(decay_linear(decay_linear(correlation(IndNeutralize(close,
    IndClass.industry), volume, 9.74928), 16.398), 3.83219), 4.8667) -
    rank(decay_linear(correlation(vwap, adv30, 4.01303), 2.6809))) * -1)"""
    a = ts_rank(decay_linear(decay_linear(correlation(
        indneutralize(d.close, d.industry), d.volume, 9.74928),
        16.398), 3.83219), 4.8667)
    b = rank(decay_linear(correlation(d.vwap, d.adv(30), 4.01303), 2.6809))
    return (a - b) * -1


def alpha092(d: Inputs):
    """min(Ts_Rank(decay_linear(((((high + low) / 2) + close) < (low + open)),
    14.7221), 18.8683), Ts_Rank(decay_linear(correlation(rank(low),
    rank(adv30), 7.58555), 6.94024), 6.80584))"""
    cond = (((d.high + d.low) / 2 + d.close) < (d.low + d.open)).astype(float)
    a = ts_rank(decay_linear(cond, 14.7221), 18.8683)
    b = ts_rank(decay_linear(correlation(rank(d.low), rank(d.adv(30)), 7.58555),
                             6.94024), 6.80584)
    return elem_min(a, b)


def alpha093(d: Inputs):
    """(Ts_Rank(decay_linear(correlation(IndNeutralize(vwap,
    IndClass.industry), adv81, 17.4193), 19.848), 7.54455) /
    rank(decay_linear(delta(((close * 0.524434) + (vwap * (1 - 0.524434))),
    2.77377), 16.2664)))"""
    a = ts_rank(decay_linear(correlation(
        indneutralize(d.vwap, d.industry), d.adv(81), 17.4193), 19.848), 7.54455)
    b = rank(decay_linear(delta(d.close * 0.524434 + d.vwap * (1 - 0.524434),
                                2.77377), 16.2664))
    return a / b


def alpha094(d: Inputs):
    """((rank((vwap - ts_min(vwap, 11.5783)))^Ts_Rank(correlation(
    Ts_Rank(vwap, 19.6462), Ts_Rank(adv60, 4.02992), 18.0926), 2.70756)) *
    -1)"""
    return (rank(d.vwap - ts_min(d.vwap, 11.5783))
            ** ts_rank(correlation(ts_rank(d.vwap, 19.6462),
                                   ts_rank(d.adv(60), 4.02992), 18.0926),
                       2.70756)) * -1


def alpha095(d: Inputs):
    """(rank((open - ts_min(open, 12.4105))) < Ts_Rank((rank(correlation(
    sum(((high + low) / 2), 19.1351), sum(adv40, 19.1351), 12.8742))^5),
    11.7584))"""
    return (rank(d.open - ts_min(d.open, 12.4105))
            < ts_rank(rank(correlation(ts_sum((d.high + d.low) / 2, 19.1351),
                                       ts_sum(d.adv(40), 19.1351),
                                       12.8742)) ** 5, 11.7584)).astype(float)


def alpha096(d: Inputs):
    """(max(Ts_Rank(decay_linear(correlation(rank(vwap), rank(volume),
    3.83878), 4.16783), 8.38151),
    Ts_Rank(decay_linear(Ts_ArgMax(correlation(Ts_Rank(close, 7.45404),
    Ts_Rank(adv60, 4.13242), 3.65459), 12.6556), 14.0365), 13.4143)) * -1)"""
    a = ts_rank(decay_linear(correlation(rank(d.vwap), rank(d.volume), 3.83878),
                             4.16783), 8.38151)
    b = ts_rank(decay_linear(ts_argmax(correlation(
        ts_rank(d.close, 7.45404), ts_rank(d.adv(60), 4.13242), 3.65459),
        12.6556), 14.0365), 13.4143)
    return elem_max(a, b) * -1


def alpha097(d: Inputs):
    """((rank(decay_linear(delta(IndNeutralize(((low * 0.721001) + (vwap * (1
    - 0.721001))), IndClass.industry), 3.3705), 20.4523)) -
    Ts_Rank(decay_linear(Ts_Rank(correlation(Ts_Rank(low, 7.87871),
    Ts_Rank(adv60, 17.255), 4.97547), 18.5925), 15.7152), 6.71659)) * -1)"""
    a = rank(decay_linear(delta(indneutralize(
        d.low * 0.721001 + d.vwap * (1 - 0.721001), d.industry), 3.3705),
        20.4523))
    b = ts_rank(decay_linear(ts_rank(correlation(
        ts_rank(d.low, 7.87871), ts_rank(d.adv(60), 17.255), 4.97547),
        18.5925), 15.7152), 6.71659)
    return (a - b) * -1


def alpha098(d: Inputs):
    """(rank(decay_linear(correlation(vwap, sum(adv5, 26.4719), 4.58418),
    7.18088)) - rank(decay_linear(Ts_Rank(Ts_ArgMin(correlation(rank(open),
    rank(adv15), 20.8187), 8.62571), 6.95668), 8.07206)))"""
    a = rank(decay_linear(correlation(d.vwap, ts_sum(d.adv(5), 26.4719),
                                      4.58418), 7.18088))
    b = rank(decay_linear(ts_rank(ts_argmin(correlation(
        rank(d.open), rank(d.adv(15)), 20.8187), 8.62571), 6.95668), 8.07206))
    return a - b


def alpha099(d: Inputs):
    """((rank(correlation(sum(((high + low) / 2), 19.8975), sum(adv60,
    19.8975), 8.8136)) < rank(correlation(low, volume, 6.28259))) * -1)"""
    return (rank(correlation(ts_sum((d.high + d.low) / 2, 19.8975),
                             ts_sum(d.adv(60), 19.8975), 8.8136))
            < rank(correlation(d.low, d.volume, 6.28259))).astype(float) * -1


def alpha100(d: Inputs):
    """(0 - (1 * (((1.5 * scale(indneutralize(indneutralize(rank(((((close -
    low) - (high - close)) / (high - low)) * volume)), IndClass.subindustry),
    IndClass.subindustry))) - scale(indneutralize((correlation(close,
    rank(adv20), 5) - rank(ts_argmin(close, 30))), IndClass.subindustry))) *
    (volume / adv20))))"""
    x = rank(((d.close - d.low) - (d.high - d.close)) / (d.high - d.low) * d.volume)
    a = 1.5 * scale(indneutralize(indneutralize(x, d.subindustry), d.subindustry))
    b = scale(indneutralize(correlation(d.close, rank(d.adv(20)), 5)
                            - rank(ts_argmin(d.close, 30)), d.subindustry))
    return 0 - ((a - b) * (d.volume / d.adv(20)))


def alpha101(d: Inputs):
    """((close - open) / ((high - low) + .001))"""
    return (d.close - d.open) / ((d.high - d.low) + 0.001)


ALL_ALPHAS = {i: globals()[f"alpha{i:03d}"] for i in range(1, 102)}


def compute_alpha(i: int, inputs: Inputs) -> pd.DataFrame:
    """Compute alpha #i, with +/-inf replaced by NaN."""
    out = ALL_ALPHAS[i](inputs)
    return out.replace([np.inf, -np.inf], np.nan)
