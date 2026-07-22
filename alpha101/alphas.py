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
    close), 2.), 5)) - 0.5)

    Recency of the largest squared shock over the past 5 days, where the shock
    is 20-day volatility on down days and the price itself on up days, ranked
    cross-sectionally and centred at zero.

    Why it matters: It isolates names whose biggest recent volatility event is
    freshest, capturing the short-horizon reversal that tends to follow an
    idiosyncratic volatility spike.
    """
    inner = where(d.returns < 0, stddev(d.returns, 20), d.close)
    return rank(ts_argmax(signedpower(inner, 2.0), 5)) - 0.5


def alpha002(d: Inputs):
    """(-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) /
    open)), 6))

    Six-day correlation between two-day volume growth and the intraday
    open-to-close return, sign-flipped.

    Why it matters: When volume expansion moves in lockstep with intraday
    gains, the buying is crowded and typically exhausts; the negative sign bets
    on that unwind.
    """
    return -1 * correlation(rank(delta(log(d.volume), 2)),
                            rank((d.close - d.open) / d.open), 6)


def alpha003(d: Inputs):
    """(-1 * correlation(rank(open), rank(volume), 10))

    Negated 10-day correlation between the cross-sectional rank of the open and
    the rank of volume.

    Why it matters: This is the canonical price-volume divergence test: a rally
    that needs heavy volume to sustain itself is weak, so the alpha prefers
    names rising on light volume.
    """
    return -1 * correlation(rank(d.open), rank(d.volume), 10)


def alpha004(d: Inputs):
    """(-1 * Ts_Rank(rank(low), 9))

    Where today's cross-sectional rank of the low sits within its own 9-day
    history, negated.

    Why it matters: A low that has climbed to the top of its recent range marks
    a stock that has run without pulling back, the classic setup for short-term
    mean reversion.
    """
    return -1 * ts_rank(rank(d.low), 9)


def alpha005(d: Inputs):
    """(rank((open - (sum(vwap, 10) / 10))) * (-1 * abs(rank((close -
    vwap)))))

    The opening price relative to the 10-day average VWAP, scaled by how far
    the close sits from VWAP.

    Why it matters: It trades the dislocation between where a stock opened and
    where it has actually been transacting, and that reversion is strongest
    when the close is far from VWAP.
    """
    return rank(d.open - ts_sum(d.vwap, 10) / 10) * (-1 * rank(d.close - d.vwap).abs())


def alpha006(d: Inputs):
    """(-1 * correlation(open, volume, 10))

    Negated raw 10-day correlation between open and volume.

    Why it matters: As the unranked sibling of Alpha#3 it keeps raw magnitudes,
    so large and liquid moves dominate rather than being flattened by ranking.
    """
    return -1 * correlation(d.open, d.volume, 10)


def alpha007(d: Inputs):
    """((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 60)) *
    sign(delta(close, 7))) : (-1 * 1))

    On days when volume exceeds its 20-day average, fade the 7-day price change
    scaled by how extreme it is against 60 days of history; otherwise hold a
    flat short.

    Why it matters: Heavy volume confirms that a move is real, and real moves
    of unusual size are precisely the ones that snap back.
    """
    return where(d.adv(20) < d.volume,
                 -1 * ts_rank(delta(d.close, 7).abs(), 60) * sign(delta(d.close, 7)),
                 -1.0)


def alpha008(d: Inputs):
    """(-1 * rank(((sum(open, 5) * sum(returns, 5)) - delay((sum(open, 5) *
    sum(returns, 5)), 10))))

    Ten-day change in the product of the 5-day price sum and the 5-day return
    sum, negated.

    Why it matters: This is momentum-of-momentum: it fades names whose combined
    price level and return activity has accelerated over the prior fortnight.
    """
    x = ts_sum(d.open, 5) * ts_sum(d.returns, 5)
    return -1 * rank(x - delay(x, 10))


def alpha009(d: Inputs):
    """((0 < ts_min(delta(close, 1), 5)) ? delta(close, 1) :
    ((ts_max(delta(close, 1), 5) < 0) ? delta(close, 1) : (-1 * delta(close,
    1))))

    Keep the one-day price change when the past 5 days all moved in one
    direction, and reverse it otherwise.

    Why it matters: It separates genuine trends from noise, riding momentum
    when it is persistent and fading it when the tape is choppy.
    """
    dc = delta(d.close, 1)
    return where(0 < ts_min(dc, 5), dc, where(ts_max(dc, 5) < 0, dc, -1 * dc))


def alpha010(d: Inputs):
    """rank(((0 < ts_min(delta(close, 1), 4)) ? delta(close, 1) :
    ((ts_max(delta(close, 1), 4) < 0) ? delta(close, 1) : (-1 * delta(close,
    1)))))

    The 4-day version of Alpha#9, passed through a cross-sectional rank.

    Why it matters: The shorter window makes the trend-versus-noise test more
    reactive, and ranking makes the output comparable across names of very
    different volatility.
    """
    dc = delta(d.close, 1)
    return rank(where(0 < ts_min(dc, 4), dc, where(ts_max(dc, 4) < 0, dc, -1 * dc)))


def alpha011(d: Inputs):
    """((rank(ts_max((vwap - close), 3)) + rank(ts_min((vwap - close), 3))) *
    rank(delta(volume, 3)))

    The 3-day high and low of the VWAP-minus-close spread, multiplied by the
    3-day change in volume.

    Why it matters: The VWAP-close spread measures intraday buying versus
    selling pressure, and the volume term reveals whether that pressure carries
    any conviction.
    """
    x = d.vwap - d.close
    return (rank(ts_max(x, 3)) + rank(ts_min(x, 3))) * rank(delta(d.volume, 3))


def alpha012(d: Inputs):
    """(sign(delta(volume, 1)) * (-1 * delta(close, 1)))

    One-day price reversal with its direction set by whether volume rose or
    fell.

    Why it matters: It is the purest statement of volume-confirmed short-term
    reversal: moves accompanied by rising volume are the most likely to
    retrace.
    """
    return sign(delta(d.volume, 1)) * (-1 * delta(d.close, 1))


def alpha013(d: Inputs):
    """(-1 * rank(covariance(rank(close), rank(volume), 5)))

    Negated rank of the 5-day covariance between ranked close and ranked
    volume.

    Why it matters: Co-movement of price and volume marks crowded positioning,
    and crowded moves are the ones that eventually unwind.
    """
    return -1 * rank(covariance(rank(d.close), rank(d.volume), 5))


def alpha014(d: Inputs):
    """((-1 * rank(delta(returns, 3))) * correlation(open, volume, 10))

    Three-day return acceleration combined with the 10-day open-volume
    correlation.

    Why it matters: Pairing a stock's rate of change of returns with its
    price-volume structure flags names accelerating into heavy participation, a
    classic exhaustion signature.
    """
    return -1 * rank(delta(d.returns, 3)) * correlation(d.open, d.volume, 10)


def alpha015(d: Inputs):
    """(-1 * sum(rank(correlation(rank(high), rank(volume), 3)), 3))

    Three-day sum of the ranked 3-day correlation between ranked high and
    ranked volume, negated.

    Why it matters: Summing keeps the signal alive only where high-volume
    strength has persisted for several days, which is where the reversal odds
    are best.
    """
    return -1 * ts_sum(rank(correlation(rank(d.high), rank(d.volume), 3)), 3)


def alpha016(d: Inputs):
    """(-1 * rank(covariance(rank(high), rank(volume), 5)))

    Negated rank of the 5-day covariance between ranked high and ranked volume.

    Why it matters: It applies the crowding logic of Alpha#13 to the day's
    high, so it keys on intraday buying extremes rather than closing levels.
    """
    return -1 * rank(covariance(rank(d.high), rank(d.volume), 5))


def alpha017(d: Inputs):
    """(((-1 * rank(ts_rank(close, 10))) * rank(delta(delta(close, 1), 1))) *
    rank(ts_rank((volume / adv20), 5)))

    Product of the price's position in its 10-day range, its two-day
    acceleration, and its relative volume.

    Why it matters: Demanding three independent confirmations of overextension
    before taking a position sharply raises the precision of the reversal call.
    """
    return (-1 * rank(ts_rank(d.close, 10))
            * rank(delta(delta(d.close, 1), 1))
            * rank(ts_rank(d.volume / d.adv(20), 5)))


def alpha018(d: Inputs):
    """(-1 * rank(((stddev(abs((close - open)), 5) + (close - open)) +
    correlation(close, open, 10))))

    Negated rank of intraday-body volatility plus today's body plus the 10-day
    close-open correlation.

    Why it matters: It treats unstable intraday behaviour as a red flag, since
    stocks whose open-to-close bodies are erratic tend to underperform.
    """
    co = d.close - d.open
    return -1 * rank(stddev(co.abs(), 5) + co + correlation(d.close, d.open, 10))


def alpha019(d: Inputs):
    """((-1 * sign(((close - delay(close, 7)) + delta(close, 7)))) * (1 +
    rank((1 + sum(returns, 250)))))

    Reverse the 7-day price move, scaled by the rank of the trailing 250-day
    return.

    Why it matters: It deliberately blends horizons, fading the past week while
    still respecting where a stock stands on one-year momentum.
    """
    return (-1 * sign((d.close - delay(d.close, 7)) + delta(d.close, 7))
            * (1 + rank(1 + ts_sum(d.returns, 250))))


def alpha020(d: Inputs):
    """(((-1 * rank((open - delay(high, 1)))) * rank((open - delay(close,
    1)))) * rank((open - delay(low, 1))))

    Product of the opening gap measured against yesterday's high, close, and
    low.

    Why it matters: A stock gapping above all three prior reference levels has
    priced in too much overnight news, and overnight gaps mean-revert strongly.
    """
    return (-1 * rank(d.open - delay(d.high, 1))
            * rank(d.open - delay(d.close, 1))
            * rank(d.open - delay(d.low, 1)))


def alpha021(d: Inputs):
    """((((sum(close, 8) / 8) + stddev(close, 8)) < (sum(close, 2) / 2)) ?
    (-1 * 1) : (((sum(close, 2) / 2) < ((sum(close, 8) / 8) - stddev(close,
    8))) ? 1 : (((1 < (volume / adv20)) || ((volume / adv20) == 1)) ? 1 :
    (-1 * 1))))

    A Bollinger-style rule: short when the 2-day average sits above the 8-day
    average plus one standard deviation, go long in the mirror case, and
    otherwise fall back on a relative-volume test.

    Why it matters: It is a complete self-contained mean-reversion system, with
    a volatility-scaled band and a liquidity tiebreaker for the ambiguous
    middle.
    """
    m8, s8 = ts_mean(d.close, 8), stddev(d.close, 8)
    m2 = ts_mean(d.close, 2)
    vr = d.volume / d.adv(20)
    return where(m8 + s8 < m2, -1.0,
                 where(m2 < m8 - s8, 1.0, where(vr >= 1, 1.0, -1.0)))


def alpha022(d: Inputs):
    """(-1 * (delta(correlation(high, volume, 5), 5) * rank(stddev(close,
    20))))

    Five-day change in the high-volume correlation, scaled by 20-day price
    volatility, negated.

    Why it matters: A shift in the price-volume relationship signals a regime
    change, and volatility scaling concentrates the bet where such shifts
    matter most.
    """
    return -1 * delta(correlation(d.high, d.volume, 5), 5) * rank(stddev(d.close, 20))


def alpha023(d: Inputs):
    """(((sum(high, 20) / 20) < high) ? (-1 * delta(high, 2)) : 0)

    When today's high exceeds the 20-day average high, fade the two-day change
    in highs; otherwise stay flat.

    Why it matters: It is a targeted breakout fade that only fires once a stock
    has genuinely extended above its recent ceiling.
    """
    return where(ts_mean(d.high, 20) < d.high, -1 * delta(d.high, 2), 0.0)


def alpha024(d: Inputs):
    """((((delta((sum(close, 100) / 100), 100) / delay(close, 100)) < 0.05) ||
    ((delta((sum(close, 100) / 100), 100) / delay(close, 100)) == 0.05)) ?
    (-1 * (close - ts_min(close, 100))) : (-1 * delta(close, 3)))

    In regimes where the 100-day average price has drifted less than 5%, fade
    the distance from the 100-day low; otherwise fade the 3-day move.

    Why it matters: The explicit regime switch applies long-horizon reversion
    in quiet markets and short-horizon reversion in trending ones.
    """
    chg = delta(ts_mean(d.close, 100), 100) / delay(d.close, 100)
    return where(chg <= 0.05,
                 -1 * (d.close - ts_min(d.close, 100)),
                 -1 * delta(d.close, 3))


def alpha025(d: Inputs):
    """rank(((((-1 * returns) * adv20) * vwap) * (high - close)))

    Rank of the product of negated returns, dollar volume, VWAP, and the
    high-to-close distance.

    Why it matters: It weights reversal by liquidity and by how weakly the
    stock closed against its high, favouring big liquid names that faded into
    the bell.
    """
    return rank(-1 * d.returns * d.adv(20) * d.vwap * (d.high - d.close))


def alpha026(d: Inputs):
    """(-1 * ts_max(correlation(ts_rank(volume, 5), ts_rank(high, 5), 5), 3))

    Negated 3-day maximum of the 5-day correlation between time-ranked volume
    and time-ranked high.

    Why it matters: Taking the maximum makes it fire on the single most crowded
    day in the window rather than on an average that would dilute it.
    """
    return -1 * ts_max(correlation(ts_rank(d.volume, 5), ts_rank(d.high, 5), 5), 3)


def alpha027(d: Inputs):
    """((0.5 < rank((sum(correlation(rank(volume), rank(vwap), 6), 2) / 2.0)))
    ? (-1 * 1) : 1)

    A binary short or long depending on whether the ranked 2-day average of the
    volume-VWAP correlation exceeds one half.

    Why it matters: Collapsing a noisy continuous signal into a clean
    dollar-neutral coin-flip is robust precisely when the underlying
    correlation is unstable.
    """
    x = rank(ts_sum(correlation(rank(d.volume), rank(d.vwap), 6), 2) / 2.0)
    return where(0.5 < x, -1.0, 1.0)


def alpha028(d: Inputs):
    """scale(((correlation(adv20, low, 5) + ((high + low) / 2)) - close))

    Scaled combination of the 20-day-volume-to-low correlation with the gap
    between the day's midpoint and its close.

    Why it matters: A close below the day's midpoint is intraday weakness, and
    scaling to unit exposure makes this directly comparable with the other
    alphas.
    """
    return scale(correlation(d.adv(20), d.low, 5) + (d.high + d.low) / 2 - d.close)


def alpha029(d: Inputs):
    """(min(product(rank(rank(scale(log(sum(ts_min(rank(rank((-1 *
    rank(delta((close - 1), 5))))), 2), 1))))), 1), 5) + ts_rank(delay((-1 *
    returns), 6), 5))

    A deeply nested chain of ranks, scales, and logs applied to the 5-day price
    change, added to a time-ranked 6-day-lagged return.

    Why it matters: The repeated ranking and log compression crush outliers,
    producing an unusually robust reversal signal out of otherwise noisy
    inputs.
    """
    inner = ts_sum(ts_min(rank(rank(-1 * rank(delta(d.close - 1, 5)))), 2), 1)
    left = ts_min(product(rank(rank(scale(log(inner)))), 1), 5)
    return left + ts_rank(delay(-1 * d.returns, 6), 5)


def alpha030(d: Inputs):
    """(((1.0 - rank(((sign((close - delay(close, 1))) + sign((delay(close, 1)
    - delay(close, 2)))) + sign((delay(close, 2) - delay(close, 3)))))) *
    sum(volume, 5)) / sum(volume, 20))

    One minus the ranked count of up-days over the last three sessions, scaled
    by the ratio of 5-day to 20-day volume.

    Why it matters: Streaks of consecutive up-days invite reversal, and the
    volume ratio confirms whether participation is genuinely expanding into the
    streak.
    """
    signs = (sign(d.close - delay(d.close, 1))
             + sign(delay(d.close, 1) - delay(d.close, 2))
             + sign(delay(d.close, 2) - delay(d.close, 3)))
    return (1.0 - rank(signs)) * ts_sum(d.volume, 5) / ts_sum(d.volume, 20)


def alpha031(d: Inputs):
    """((rank(rank(rank(decay_linear((-1 * rank(rank(delta(close, 10)))),
    10)))) + rank((-1 * delta(close, 3)))) + sign(scale(correlation(adv20,
    low, 12))))

    The sum of a decayed 10-day reversal, a 3-day reversal, and the sign of the
    12-day volume-low correlation.

    Why it matters: Blending several decay lengths into one composite
    diversifies away the timing risk of committing to any single lookback.
    """
    return (rank(rank(rank(decay_linear(-1 * rank(rank(delta(d.close, 10))), 10))))
            + rank(-1 * delta(d.close, 3))
            + sign(scale(correlation(d.adv(20), d.low, 12))))


def alpha032(d: Inputs):
    """(scale(((sum(close, 7) / 7) - close)) + (20 * scale(correlation(vwap,
    delay(close, 5), 230))))

    Seven-day mean reversion plus twenty times the scaled 230-day correlation
    between VWAP and the 5-day-lagged close.

    Why it matters: The heavy weight on the long-horizon term makes this a rare
    lead-lag alpha, hunting slow persistent relationships instead of fast
    snapbacks.
    """
    return (scale(ts_mean(d.close, 7) - d.close)
            + 20 * scale(correlation(d.vwap, delay(d.close, 5), 230)))


def alpha033(d: Inputs):
    """rank((-1 * ((1 - (open / close))^1)))

    Rank of the open-to-close intraday return.

    Why it matters: It is the simplest possible statement of intraday direction
    and serves as the baseline against which the elaborate intraday alphas
    should be judged.
    """
    return rank(-1 * (1 - d.open / d.close))


def alpha034(d: Inputs):
    """rank(((1 - rank((stddev(returns, 2) / stddev(returns, 5)))) + (1 -
    rank(delta(close, 1)))))

    Combines the ratio of 2-day to 5-day return volatility with a one-day
    reversal.

    Why it matters: It seeks stocks whose short-term volatility is subsiding
    after a decline, the stabilisation that typically precedes a bounce.
    """
    return rank((1 - rank(stddev(d.returns, 2) / stddev(d.returns, 5)))
                + (1 - rank(delta(d.close, 1))))


def alpha035(d: Inputs):
    """((Ts_Rank(volume, 32) * (1 - Ts_Rank(((close + high) - low), 16))) *
    (1 - Ts_Rank(returns, 32)))

    High time-ranked volume multiplied by low readings on both the price-range
    and the 32-day return ranks.

    Why it matters: This is a textbook accumulation signature: heavy volume
    that has not yet been rewarded with any price appreciation.
    """
    return (ts_rank(d.volume, 32)
            * (1 - ts_rank(d.close + d.high - d.low, 16))
            * (1 - ts_rank(d.returns, 32)))


def alpha036(d: Inputs):
    """(((((2.21 * rank(correlation((close - open), delay(volume, 1), 15))) +
    (0.7 * rank((open - close)))) + (0.73 * rank(Ts_Rank(delay((-1 *
    returns), 6), 5)))) + rank(abs(correlation(vwap, adv20, 6)))) + (0.6 *
    rank((((sum(close, 200) / 200) - open) * (close - open)))))

    A five-term weighted blend of the intraday body against lagged volume, the
    open-close spread, lagged returns, VWAP-liquidity correlation, and
    deviation from the 200-day average.

    Why it matters: Uniquely in this collection the weights are explicitly
    fitted, which makes it a miniature multi-factor model rather than a single
    idea.
    """
    return (2.21 * rank(correlation(d.close - d.open, delay(d.volume, 1), 15))
            + 0.7 * rank(d.open - d.close)
            + 0.73 * rank(ts_rank(delay(-1 * d.returns, 6), 5))
            + rank(correlation(d.vwap, d.adv(20), 6).abs())
            + 0.6 * rank((ts_mean(d.close, 200) - d.open) * (d.close - d.open)))


def alpha037(d: Inputs):
    """(rank(correlation(delay((open - close), 1), close, 200)) + rank((open -
    close)))

    Two-hundred-day correlation between yesterday's intraday body and the
    close, plus today's body.

    Why it matters: It tests whether a stock's open-to-close pattern has been
    persistently informative, then trades today's body only in light of that
    history.
    """
    return rank(correlation(delay(d.open - d.close, 1), d.close, 200)) + rank(d.open - d.close)


def alpha038(d: Inputs):
    """((-1 * rank(Ts_Rank(close, 10))) * rank((close / open)))

    Negated price position in the 10-day range multiplied by the close-to-open
    ratio.

    Why it matters: It doubly penalises stocks that are both near the top of
    their recent range and closed strongly, which is the most overextended
    cohort.
    """
    return -1 * rank(ts_rank(d.close, 10)) * rank(d.close / d.open)


def alpha039(d: Inputs):
    """((-1 * rank((delta(close, 7) * (1 - rank(decay_linear((volume / adv20),
    9)))))) * (1 + rank(sum(returns, 250))))

    Seven-day reversal damped by decayed relative volume and amplified by the
    ranked 250-day return.

    Why it matters: It encodes the insight that reversals are strongest when
    the original move was never confirmed by volume.
    """
    return (-1 * rank(delta(d.close, 7) * (1 - rank(decay_linear(d.volume / d.adv(20), 9))))
            * (1 + rank(ts_sum(d.returns, 250))))


def alpha040(d: Inputs):
    """((-1 * rank(stddev(high, 10))) * correlation(high, volume, 10))

    Negated rank of 10-day high volatility multiplied by the high-volume
    correlation.

    Why it matters: Charging an explicit penalty for volatility while retaining
    the crowding signal tilts the book toward calmer names.
    """
    return -1 * rank(stddev(d.high, 10)) * correlation(d.high, d.volume, 10)


def alpha041(d: Inputs):
    """(((high * low)^0.5) - vwap)

    The geometric mid-price minus VWAP.

    Why it matters: It reveals whether volume-weighted trading occurred above
    or below the geometric centre of the range, i.e. which side was the more
    aggressive.
    """
    return (d.high * d.low) ** 0.5 - d.vwap


def alpha042(d: Inputs):
    """(rank((vwap - close)) / rank((vwap + close)))

    Rank of the VWAP-close gap divided by the rank of their sum.

    Why it matters: Normalising by the price level makes the intraday
    dislocation comparable between high-priced and low-priced stocks.
    """
    return rank(d.vwap - d.close) / rank(d.vwap + d.close)


def alpha043(d: Inputs):
    """(ts_rank((volume / adv20), 20) * ts_rank((-1 * delta(close, 7)), 8))

    Time-ranked relative volume multiplied by the time-ranked 7-day reversal.

    Why it matters: Requiring elevated relative volume before taking the
    reversal filters out aimless drift in quiet names.
    """
    return ts_rank(d.volume / d.adv(20), 20) * ts_rank(-1 * delta(d.close, 7), 8)


def alpha044(d: Inputs):
    """(-1 * correlation(high, rank(volume), 5))

    Negated 5-day correlation between the high and ranked volume.

    Why it matters: It is a compact price-volume divergence test that uses the
    day's high rather than the open as its price anchor.
    """
    return -1 * correlation(d.high, rank(d.volume), 5)


def alpha045(d: Inputs):
    """(-1 * ((rank((sum(delay(close, 5), 20) / 20)) * correlation(close,
    volume, 2)) * rank(correlation(sum(close, 5), sum(close, 20), 2))))

    Product of the ranked 20-day average of the lagged close, a 2-day
    price-volume correlation, and the correlation between 5-day and 20-day
    price sums, negated.

    Why it matters: The final term measures whether short- and long-horizon
    trends agree, so the alpha fades names where the two horizons have
    converged.
    """
    return -1 * (rank(ts_mean(delay(d.close, 5), 20))
                 * correlation(d.close, d.volume, 2)
                 * rank(correlation(ts_sum(d.close, 5), ts_sum(d.close, 20), 2)))


def alpha046(d: Inputs):
    """((0.25 < (((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close,
    10) - close) / 10))) ? (-1 * 1) : (((((delay(close, 20) - delay(close,
    10)) / 10) - ((delay(close, 10) - close) / 10)) < 0) ? 1 : ((-1 * 1) *
    (close - delay(close, 1)))))

    A three-way switch on the curvature of the price path over the last 20
    days.

    Why it matters: Measuring acceleration rather than direction lets it
    distinguish a trend that is still building from one that is quietly rolling
    over.
    """
    x = ((delay(d.close, 20) - delay(d.close, 10)) / 10
         - (delay(d.close, 10) - d.close) / 10)
    return where(0.25 < x, -1.0, where(x < 0, 1.0, -1 * (d.close - delay(d.close, 1))))


def alpha047(d: Inputs):
    """((((rank((1 / close)) * volume) / adv20) * ((high * rank((high -
    close))) / (sum(high, 5) / 5))) - rank((vwap - delay(vwap, 5))))

    Inverse-price-weighted relative volume times the high-close position, minus
    the 5-day VWAP change.

    Why it matters: The 1/close term deliberately tilts toward lower-priced
    names, where the same dollar flow moves the price considerably further.
    """
    return ((rank(1 / d.close) * d.volume / d.adv(20))
            * (d.high * rank(d.high - d.close) / ts_mean(d.high, 5))
            - rank(d.vwap - delay(d.vwap, 5)))


def alpha048(d: Inputs):
    """(indneutralize(((correlation(delta(close, 1), delta(delay(close, 1),
    1), 250) * delta(close, 1)) / close), IndClass.subindustry) /
    sum(((delta(close, 1) / delay(close, 1))^2), 250))

    Industry-neutral autocorrelation of daily price changes, divided by 250-day
    realised variance.

    Why it matters: Stripping out sector effects and normalising by risk
    isolates a stock's own return serial-dependence relative to its peers.
    """
    num = indneutralize(
        correlation(delta(d.close, 1), delta(delay(d.close, 1), 1), 250)
        * delta(d.close, 1) / d.close,
        d.subindustry)
    return num / ts_sum((delta(d.close, 1) / delay(d.close, 1)) ** 2, 250)


def alpha049(d: Inputs):
    """(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) -
    close) / 10)) < (-1 * 0.1)) ? 1 : ((-1 * 1) * (close - delay(close, 1))))

    Go long when the 20-day price path is decelerating sharply below -0.1, and
    otherwise fade the one-day move.

    Why it matters: It is a threshold variant of Alpha#46 that only takes the
    contrarian long after a pronounced downside break.
    """
    x = ((delay(d.close, 20) - delay(d.close, 10)) / 10
         - (delay(d.close, 10) - d.close) / 10)
    return where(x < -0.1, 1.0, -1 * (d.close - delay(d.close, 1)))


def alpha050(d: Inputs):
    """(-1 * ts_max(rank(correlation(rank(volume), rank(vwap), 5)), 5))

    Negated 5-day maximum of the ranked volume-VWAP rank correlation.

    Why it matters: Using the maximum over the window makes it fire at peak
    crowding, the moment of greatest reversal potential.
    """
    return -1 * ts_max(rank(correlation(rank(d.volume), rank(d.vwap), 5)), 5)


def alpha051(d: Inputs):
    """(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) -
    close) / 10)) < (-1 * 0.05)) ? 1 : ((-1 * 1) * (close - delay(close,
    1))))

    The same deceleration rule as Alpha#49 but with a looser -0.05 threshold.

    Why it matters: Having both thresholds available lets a portfolio tune how
    sensitive it wants to be to trend breaks.
    """
    x = ((delay(d.close, 20) - delay(d.close, 10)) / 10
         - (delay(d.close, 10) - d.close) / 10)
    return where(x < -0.05, 1.0, -1 * (d.close - delay(d.close, 1)))


def alpha052(d: Inputs):
    """((((-1 * ts_min(low, 5)) + delay(ts_min(low, 5), 5)) *
    rank(((sum(returns, 240) - sum(returns, 20)) / 220))) * ts_rank(volume,
    5))

    Change in the 5-day low over the past week, times the ranked
    240-day-minus-20-day return, times time-ranked volume.

    Why it matters: The return term is essentially classic
    twelve-month-minus-one-month momentum, combined here with a support-level
    breakout and volume confirmation.
    """
    ml = ts_min(d.low, 5)
    return ((-1 * ml + delay(ml, 5))
            * rank((ts_sum(d.returns, 240) - ts_sum(d.returns, 20)) / 220)
            * ts_rank(d.volume, 5))


def alpha053(d: Inputs):
    """(-1 * delta((((close - low) - (high - close)) / (close - low)), 9))

    Negated 9-day change in where the close sits between the low and the high.

    Why it matters: A steady deterioration in closing position within the range
    reveals weakening demand well before it appears in the price level itself.
    """
    return -1 * delta(((d.close - d.low) - (d.high - d.close)) / (d.close - d.low), 9)


def alpha054(d: Inputs):
    """((-1 * ((low - close) * (open^5))) / ((low - high) * (close^5)))

    Close position within the range, with the open and close raised to the
    fifth power.

    Why it matters: The high exponents sharply amplify the open-versus-close
    relationship, turning a mild intraday tilt into a decisive signal.
    """
    return (-1 * (d.low - d.close) * d.open ** 5) / ((d.low - d.high) * d.close ** 5)


def alpha055(d: Inputs):
    """(-1 * correlation(rank(((close - ts_min(low, 12)) / (ts_max(high, 12) -
    ts_min(low, 12)))), rank(volume), 6))

    Negated 6-day correlation between the ranked 12-day stochastic oscillator
    and ranked volume.

    Why it matters: It imports a classic overbought/oversold technical
    indicator into the framework and fades it only when volume agrees.
    """
    stoch = (d.close - ts_min(d.low, 12)) / (ts_max(d.high, 12) - ts_min(d.low, 12))
    return -1 * correlation(rank(stoch), rank(d.volume), 6)


def alpha056(d: Inputs):
    """(0 - (1 * (rank((sum(returns, 10) / sum(sum(returns, 2), 3))) *
    rank((returns * cap)))))

    Ratio of the 10-day return to a weighted four-day return, times the
    cap-weighted return, negated.

    Why it matters: It is the only alpha that uses market capitalisation,
    giving it a distinct size tilt that bets against large-cap-driven
    short-term returns.
    """
    return 0 - (rank(ts_sum(d.returns, 10) / ts_sum(ts_sum(d.returns, 2), 3))
                * rank(d.returns * d.cap))


def alpha057(d: Inputs):
    """(0 - (1 * ((close - vwap) / decay_linear(rank(ts_argmax(close, 30)),
    2))))

    Close-minus-VWAP divided by the decayed recency of the 30-day price peak.

    Why it matters: The same intraday dislocation is treated as far more
    significant when the stock's 30-day high is stale rather than freshly set.
    """
    return 0 - (d.close - d.vwap) / decay_linear(rank(ts_argmax(d.close, 30)), 2)


def alpha058(d: Inputs):
    """(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(vwap,
    IndClass.sector), volume, 3.92795), 7.89291), 5.50322))

    Sector-neutral VWAP correlated with volume, decayed and time-ranked,
    negated.

    Why it matters: Neutralising by sector first ensures the price-volume
    crowding being measured is stock-specific rather than a whole sector moving
    together.
    """
    return -1 * ts_rank(decay_linear(
        correlation(indneutralize(d.vwap, d.sector), d.volume, 3.92795),
        7.89291), 5.50322)


def alpha059(d: Inputs):
    """(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(((vwap * 0.728317)
    + (vwap * (1 - 0.728317))), IndClass.industry), volume, 4.25197),
    16.2289), 8.19648))

    The industry-neutral counterpart of Alpha#58 over longer windows. The
    0.728317 blend of VWAP with itself collapses to plain VWAP, reproduced here
    as printed in the paper.

    Why it matters: Industry is a finer partition than sector, so it removes
    more common variation and leaves a cleaner idiosyncratic signal.
    """
    x = d.vwap * 0.728317 + d.vwap * (1 - 0.728317)
    return -1 * ts_rank(decay_linear(
        correlation(indneutralize(x, d.industry), d.volume, 4.25197),
        16.2289), 8.19648)


def alpha060(d: Inputs):
    """(0 - (1 * ((2 * scale(rank(((((close - low) - (high - close)) / (high -
    low)) * volume)))) - scale(rank(ts_argmax(close, 10))))))

    Volume-weighted close position within the range, set against the recency of
    the 10-day high, negated.

    Why it matters: It combines a Chaikin-style money-flow measure with peak
    recency, so flow only counts when the stock is not already at a fresh high.
    """
    x = ((d.close - d.low) - (d.high - d.close)) / (d.high - d.low) * d.volume
    return 0 - (2 * scale(rank(x)) - scale(rank(ts_argmax(d.close, 10))))


def alpha061(d: Inputs):
    """(rank((vwap - ts_min(vwap, 16.1219))) < rank(correlation(vwap, adv180,
    17.9282)))

    Tests whether VWAP's distance above its 16-day low is smaller than its
    correlation with 180-day volume.

    Why it matters: It picks out names still near their lows whose prices track
    liquidity closely, a value-and-liquidity interaction.
    """
    return (rank(d.vwap - ts_min(d.vwap, 16.1219))
            < rank(correlation(d.vwap, d.adv(180), 17.9282))).astype(float)


def alpha062(d: Inputs):
    """((rank(correlation(vwap, sum(adv20, 22.4101), 9.91009)) <
    rank(((rank(open) + rank(open)) < (rank(((high + low) / 2)) +
    rank(high))))) * -1)

    Compares the VWAP-to-cumulative-liquidity correlation against a rank test
    on the open versus the day's midpoint and high, negated.

    Why it matters: It hunts for divergence between liquidity-driven pricing
    and the day's own intraday structure.
    """
    inner = ((rank(d.open) + rank(d.open))
             < (rank((d.high + d.low) / 2) + rank(d.high))).astype(float)
    return (rank(correlation(d.vwap, ts_sum(d.adv(20), 22.4101), 9.91009))
            < rank(inner)).astype(float) * -1


def alpha063(d: Inputs):
    """((rank(decay_linear(delta(IndNeutralize(close, IndClass.industry),
    2.25164), 8.22237)) - rank(decay_linear(correlation(((vwap * 0.318108) +
    (open * (1 - 0.318108))), sum(adv180, 37.2467), 13.557), 12.2883))) * -1)

    Industry-neutral decayed close momentum minus a decayed VWAP/open blend
    correlated with long-horizon volume.

    Why it matters: It separates a stock's industry-relative trend from moves
    that are merely a by-product of liquidity.
    """
    return (rank(decay_linear(delta(indneutralize(d.close, d.industry), 2.25164), 8.22237))
            - rank(decay_linear(correlation(
                d.vwap * 0.318108 + d.open * (1 - 0.318108),
                ts_sum(d.adv(180), 37.2467), 13.557), 12.2883))) * -1


def alpha064(d: Inputs):
    """((rank(correlation(sum(((open * 0.178404) + (low * (1 - 0.178404))),
    12.7054), sum(adv120, 12.7054), 16.6208)) < rank(delta(((((high + low) /
    2) * 0.178404) + (vwap * (1 - 0.178404))), 3.69741))) * -1)

    Compares a long-window open/low blend against 120-day liquidity with the
    short-term change in a midpoint/VWAP blend, negated.

    Why it matters: Contrasting a slow liquidity relationship with a fast price
    change lets the alpha trade the gap between the two.
    """
    return (rank(correlation(
                ts_sum(d.open * 0.178404 + d.low * (1 - 0.178404), 12.7054),
                ts_sum(d.adv(120), 12.7054), 16.6208))
            < rank(delta((d.high + d.low) / 2 * 0.178404
                         + d.vwap * (1 - 0.178404), 3.69741))
            ).astype(float) * -1


def alpha065(d: Inputs):
    """((rank(correlation(((open * 0.00817205) + (vwap * (1 - 0.00817205))),
    sum(adv60, 8.6911), 6.40374)) < rank((open - ts_min(open, 13.635)))) *
    -1)

    Compares the open/VWAP blend against 60-day liquidity with the open's
    distance from its 13-day minimum, negated.

    Why it matters: Adding an explicit distance-from-recent-floor term
    conditions the liquidity signal on where the stock sits in its range.
    """
    return (rank(correlation(d.open * 0.00817205 + d.vwap * (1 - 0.00817205),
                             ts_sum(d.adv(60), 8.6911), 6.40374))
            < rank(d.open - ts_min(d.open, 13.635))).astype(float) * -1


def alpha066(d: Inputs):
    """((rank(decay_linear(delta(vwap, 3.51013), 7.23052)) +
    Ts_Rank(decay_linear(((((low * 0.96633) + (low * (1 - 0.96633))) - vwap)
    / (open - ((high + low) / 2))), 11.4157), 6.72611)) * -1)

    Decayed VWAP momentum plus a time-ranked, range-normalised low-versus-VWAP
    term, negated. The 0.96633 blend of the low with itself reduces to the low,
    as printed.

    Why it matters: It fades VWAP trend while accounting for where the low sits
    relative to the day's centre.
    """
    x = (d.low * 0.96633 + d.low * (1 - 0.96633) - d.vwap) / (d.open - (d.high + d.low) / 2)
    return (rank(decay_linear(delta(d.vwap, 3.51013), 7.23052))
            + ts_rank(decay_linear(x, 11.4157), 6.72611)) * -1


def alpha067(d: Inputs):
    """((rank((high - ts_min(high, 2.14593)))^rank(correlation(
    IndNeutralize(vwap, IndClass.sector), IndNeutralize(adv20,
    IndClass.subindustry), 6.02936))) * -1)

    The high's distance from its 2-day minimum, raised to the power of a
    sector-neutral VWAP versus subindustry-neutral liquidity correlation,
    negated.

    Why it matters: The exponent form lets the industry-neutral correlation
    amplify or damp the price extension rather than merely add to it.
    """
    return (rank(d.high - ts_min(d.high, 2.14593))
            ** rank(correlation(indneutralize(d.vwap, d.sector),
                                indneutralize(d.adv(20), d.subindustry),
                                6.02936))) * -1


def alpha068(d: Inputs):
    """((Ts_Rank(correlation(rank(high), rank(adv15), 8.91644), 13.9333) <
    rank(delta(((close * 0.518371) + (low * (1 - 0.518371))), 1.06157))) *
    -1)

    Compares the time-ranked high-versus-liquidity correlation with the change
    in a close/low blend, negated.

    Why it matters: Its short 15-day liquidity window makes it sensitive to
    recent shifts in who is actually trading the name.
    """
    return (ts_rank(correlation(rank(d.high), rank(d.adv(15)), 8.91644), 13.9333)
            < rank(delta(d.close * 0.518371 + d.low * (1 - 0.518371), 1.06157))
            ).astype(float) * -1


def alpha069(d: Inputs):
    """((rank(ts_max(delta(IndNeutralize(vwap, IndClass.industry), 2.72412),
    4.79344))^Ts_Rank(correlation(((close * 0.490655) + (vwap * (1 -
    0.490655))), adv20, 4.92416), 9.0615)) * -1)

    Extremes of industry-neutral VWAP change raised to the power of a
    close/VWAP-versus-liquidity correlation, negated.

    Why it matters: Industry-neutralising before taking extremes ensures the
    outlier being measured is genuinely stock-specific.
    """
    return (rank(ts_max(delta(indneutralize(d.vwap, d.industry), 2.72412), 4.79344))
            ** ts_rank(correlation(d.close * 0.490655 + d.vwap * (1 - 0.490655),
                                   d.adv(20), 4.92416), 9.0615)) * -1


def alpha070(d: Inputs):
    """((rank(delta(vwap, 1.29456))^Ts_Rank(correlation(IndNeutralize(close,
    IndClass.industry), adv50, 17.8256), 17.9171)) * -1)

    One-day VWAP change raised to the power of the industry-neutral close
    versus 50-day liquidity correlation, negated.

    Why it matters: Pairing the fastest possible price signal with a slow
    structural one means quick moves are weighted by durable relationships.
    """
    return (rank(delta(d.vwap, 1.29456))
            ** ts_rank(correlation(indneutralize(d.close, d.industry),
                                   d.adv(50), 17.8256), 17.9171)) * -1


def alpha071(d: Inputs):
    """max(Ts_Rank(decay_linear(correlation(Ts_Rank(close, 3.43976),
    Ts_Rank(adv180, 12.0647), 18.0175), 4.20501), 15.6948),
    Ts_Rank(decay_linear((rank(((low + open) - (vwap + vwap)))^2), 16.4662),
    4.4388))

    The larger of a decayed close-versus-long-liquidity correlation and a
    decayed squared rank of the low-plus-open-minus-twice-VWAP term.

    Why it matters: Taking the maximum makes it opportunistic, firing on
    whichever of two unrelated effects happens to be strongest.
    """
    a = ts_rank(decay_linear(correlation(ts_rank(d.close, 3.43976),
                                         ts_rank(d.adv(180), 12.0647),
                                         18.0175), 4.20501), 15.6948)
    b = ts_rank(decay_linear(rank((d.low + d.open) - (d.vwap + d.vwap)) ** 2,
                             16.4662), 4.4388)
    return elem_max(a, b)


def alpha072(d: Inputs):
    """(rank(decay_linear(correlation(((high + low) / 2), adv40, 8.93345),
    10.1519)) / rank(decay_linear(correlation(Ts_Rank(vwap, 3.72469),
    Ts_Rank(volume, 18.5188), 6.86671), 2.95011)))

    Ratio of a decayed midpoint-versus-liquidity correlation to a decayed
    VWAP-versus-volume rank correlation.

    Why it matters: Expressing two price-volume relationships as a ratio
    measures which of the two horizons currently dominates.
    """
    return (rank(decay_linear(correlation((d.high + d.low) / 2, d.adv(40), 8.93345), 10.1519))
            / rank(decay_linear(correlation(ts_rank(d.vwap, 3.72469),
                                            ts_rank(d.volume, 18.5188),
                                            6.86671), 2.95011)))


def alpha073(d: Inputs):
    """(max(rank(decay_linear(delta(vwap, 4.72775), 2.91864)),
    Ts_Rank(decay_linear(((delta(((open * 0.147155) + (low * (1 -
    0.147155))), 2.03608) / ((open * 0.147155) + (low * (1 - 0.147155)))) *
    -1), 3.33829), 16.7411)) * -1)

    The larger of decayed VWAP momentum and a decayed normalised open/low
    change, negated.

    Why it matters: Fading whichever momentum expression is strongest hedges
    against picking the wrong price proxy up front.
    """
    mix = d.open * 0.147155 + d.low * (1 - 0.147155)
    a = rank(decay_linear(delta(d.vwap, 4.72775), 2.91864))
    b = ts_rank(decay_linear(delta(mix, 2.03608) / mix * -1, 3.33829), 16.7411)
    return elem_max(a, b) * -1


def alpha074(d: Inputs):
    """((rank(correlation(close, sum(adv30, 37.4843), 15.1365)) <
    rank(correlation(rank(((high * 0.0261661) + (vwap * (1 - 0.0261661)))),
    rank(volume), 11.4791))) * -1)

    Compares the close-versus-cumulative-liquidity correlation with a high/VWAP
    blend against volume, negated.

    Why it matters: It sets a slow summed liquidity measure directly against a
    fast ranked one and trades the disagreement.
    """
    return (rank(correlation(d.close, ts_sum(d.adv(30), 37.4843), 15.1365))
            < rank(correlation(rank(d.high * 0.0261661 + d.vwap * (1 - 0.0261661)),
                               rank(d.volume), 11.4791))).astype(float) * -1


def alpha075(d: Inputs):
    """(rank(correlation(vwap, volume, 4.24304)) < rank(correlation(rank(low),
    rank(adv50), 12.4413)))

    Tests whether the VWAP-volume correlation sits below the
    low-versus-liquidity rank correlation.

    Why it matters: One of the few alphas left with a positive sign, it favours
    names where liquidity tracks the low rather than the traded price.
    """
    return (rank(correlation(d.vwap, d.volume, 4.24304))
            < rank(correlation(rank(d.low), rank(d.adv(50)), 12.4413))).astype(float)


def alpha076(d: Inputs):
    """(max(rank(decay_linear(delta(vwap, 1.24383), 11.8259)),
    Ts_Rank(decay_linear(Ts_Rank(correlation(IndNeutralize(low,
    IndClass.sector), adv81, 8.14941), 19.569), 17.1543), 19.383)) * -1)

    The larger of decayed VWAP momentum and a sector-neutral
    low-versus-liquidity correlation, negated.

    Why it matters: The sector-neutral leg ensures the liquidity signal is not
    just a sector rotation wearing a disguise.
    """
    a = rank(decay_linear(delta(d.vwap, 1.24383), 11.8259))
    b = ts_rank(decay_linear(ts_rank(
        correlation(indneutralize(d.low, d.sector), d.adv(81), 8.14941),
        19.569), 17.1543), 19.383)
    return elem_max(a, b) * -1


def alpha077(d: Inputs):
    """min(rank(decay_linear(((((high + low) / 2) + high) - (vwap + high)),
    20.0451)), rank(decay_linear(correlation(((high + low) / 2), adv40,
    3.1614), 5.64125)))

    The smaller of a decayed midpoint-versus-high dislocation and a decayed
    midpoint-versus-liquidity correlation.

    Why it matters: Taking the minimum makes it deliberately conservative,
    requiring both effects to be present before it sizes up.
    """
    a = rank(decay_linear((d.high + d.low) / 2 + d.high - (d.vwap + d.high), 20.0451))
    b = rank(decay_linear(correlation((d.high + d.low) / 2, d.adv(40), 3.1614), 5.64125))
    return elem_min(a, b)


def alpha078(d: Inputs):
    """(rank(correlation(sum(((low * 0.352233) + (vwap * (1 - 0.352233))),
    19.7428), sum(adv40, 19.7428), 6.83313))^rank(correlation(rank(vwap),
    rank(volume), 5.77492)))

    A low/VWAP blend against cumulative liquidity, raised to the power of the
    VWAP-volume rank correlation.

    Why it matters: Exponentiation couples a long-horizon liquidity
    relationship to a short-term one, so the two must agree to produce a large
    signal.
    """
    return (rank(correlation(ts_sum(d.low * 0.352233 + d.vwap * (1 - 0.352233), 19.7428),
                             ts_sum(d.adv(40), 19.7428), 6.83313))
            ** rank(correlation(rank(d.vwap), rank(d.volume), 5.77492)))


def alpha079(d: Inputs):
    """(rank(delta(IndNeutralize(((close * 0.60733) + (open * (1 - 0.60733))),
    IndClass.sector), 1.23438)) < rank(correlation(Ts_Rank(vwap, 3.60973),
    Ts_Rank(adv150, 9.18637), 14.6644)))

    Compares a sector-neutral close/open blend change with the
    VWAP-versus-150-day-liquidity correlation.

    Why it matters: It uses one of the longest liquidity windows in the set,
    which targets slow institutional accumulation.
    """
    return (rank(delta(indneutralize(d.close * 0.60733 + d.open * (1 - 0.60733),
                                     d.sector), 1.23438))
            < rank(correlation(ts_rank(d.vwap, 3.60973),
                               ts_rank(d.adv(150), 9.18637), 14.6644))).astype(float)


def alpha080(d: Inputs):
    """((rank(Sign(delta(IndNeutralize(((open * 0.868128) + (high * (1 -
    0.868128))), IndClass.industry), 4.04545)))^Ts_Rank(correlation(high,
    adv10, 5.11456), 5.53756)) * -1)

    Sign of an industry-neutral open/high blend change, raised to the power of
    the high-versus-10-day-liquidity correlation, negated.

    Why it matters: Reducing the price term to its sign discards magnitude
    entirely, making the alpha robust to outliers.
    """
    return (rank(sign(delta(indneutralize(d.open * 0.868128 + d.high * (1 - 0.868128),
                                          d.industry), 4.04545)))
            ** ts_rank(correlation(d.high, d.adv(10), 5.11456), 5.53756)) * -1


def alpha081(d: Inputs):
    """((rank(Log(product(rank((rank(correlation(vwap, sum(adv10, 49.6054),
    8.47743))^4)), 14.9655))) < rank(correlation(rank(vwap), rank(volume),
    5.07914))) * -1)

    Compares a log-product of VWAP-liquidity correlation ranks with the
    VWAP-volume rank correlation, negated.

    Why it matters: The product-then-log construction rewards liquidity
    relationships that persist across many days rather than spike once.
    """
    return (rank(log(product(rank(rank(correlation(
                d.vwap, ts_sum(d.adv(10), 49.6054), 8.47743)) ** 4), 14.9655)))
            < rank(correlation(rank(d.vwap), rank(d.volume), 5.07914))
            ).astype(float) * -1


def alpha082(d: Inputs):
    """(min(rank(decay_linear(delta(open, 1.46063), 14.8717)),
    Ts_Rank(decay_linear(correlation(IndNeutralize(volume, IndClass.sector),
    ((open * 0.634196) + (open * (1 - 0.634196))), 17.4842), 6.92131),
    13.4283)) * -1)

    The smaller of decayed one-day open momentum and a decayed sector-neutral
    volume-versus-open correlation. The 0.634196 blend of the open with itself
    reduces to the open, as printed.

    Why it matters: Neutralising volume by sector isolates genuinely unusual
    participation in a single name from market-wide activity.
    """
    a = rank(decay_linear(delta(d.open, 1.46063), 14.8717))
    b = ts_rank(decay_linear(correlation(
        indneutralize(d.volume, d.sector),
        d.open * 0.634196 + d.open * (1 - 0.634196), 17.4842), 6.92131), 13.4283)
    return elem_min(a, b) * -1


def alpha083(d: Inputs):
    """((rank(delay(((high - low) / (sum(close, 5) / 5)), 2)) *
    rank(rank(volume))) / (((high - low) / (sum(close, 5) / 5)) / (vwap -
    close)))

    Lagged normalised range times squared volume rank, divided by the current
    range over the VWAP-close gap.

    Why it matters: Dividing by the VWAP-close dislocation makes it a
    volatility-scaled reversal that grows as the intraday gap narrows.
    """
    x = (d.high - d.low) / ts_mean(d.close, 5)
    return rank(delay(x, 2)) * rank(rank(d.volume)) / (x / (d.vwap - d.close))


def alpha084(d: Inputs):
    """SignedPower(Ts_Rank((vwap - ts_max(vwap, 15.3217)), 20.7127),
    delta(close, 4.96796))

    The time-ranked distance of VWAP below its 15-day maximum, raised to the
    power of the 5-day close change.

    Why it matters: Uniquely the exponent is itself a price change, so recent
    momentum controls how aggressively the VWAP drawdown is expressed.
    """
    return signedpower(ts_rank(d.vwap - ts_max(d.vwap, 15.3217), 20.7127),
                       delta(d.close, 4.96796))


def alpha085(d: Inputs):
    """(rank(correlation(((high * 0.876703) + (close * (1 - 0.876703))),
    adv30, 9.61331))^rank(correlation(Ts_Rank(((high + low) / 2), 3.70596),
    Ts_Rank(volume, 10.1595), 7.11408)))

    A high/close blend against 30-day liquidity, raised to the power of a
    midpoint-versus-volume time-rank correlation.

    Why it matters: Because both legs are correlations, the alpha only reaches
    an extreme when two independent price-volume relationships align.
    """
    return (rank(correlation(d.high * 0.876703 + d.close * (1 - 0.876703),
                             d.adv(30), 9.61331))
            ** rank(correlation(ts_rank((d.high + d.low) / 2, 3.70596),
                                ts_rank(d.volume, 10.1595), 7.11408)))


def alpha086(d: Inputs):
    """((Ts_Rank(correlation(close, sum(adv20, 14.7444), 6.00049), 20.4195) <
    rank(((open + close) - (vwap + open)))) * -1)

    Compares the time-ranked close-versus-cumulative-liquidity correlation with
    the ranked close-minus-VWAP gap, negated.

    Why it matters: It sets a slow liquidity relationship directly against the
    day's own intraday dislocation.
    """
    return (ts_rank(correlation(d.close, ts_sum(d.adv(20), 14.7444), 6.00049), 20.4195)
            < rank((d.open + d.close) - (d.vwap + d.open))).astype(float) * -1


def alpha087(d: Inputs):
    """(max(rank(decay_linear(delta(((close * 0.369701) + (vwap * (1 -
    0.369701))), 1.91233), 2.65461)),
    Ts_Rank(decay_linear(abs(correlation(IndNeutralize(adv81,
    IndClass.industry), close, 13.4132)), 4.89768), 14.4535)) * -1)

    The larger of a decayed close/VWAP blend change and a decayed absolute
    industry-neutral liquidity-close correlation, negated.

    Why it matters: Taking the absolute value means the strength of the
    relationship matters while its direction deliberately does not.
    """
    a = rank(decay_linear(delta(d.close * 0.369701 + d.vwap * (1 - 0.369701),
                                1.91233), 2.65461))
    b = ts_rank(decay_linear(correlation(
        indneutralize(d.adv(81), d.industry), d.close, 13.4132).abs(),
        4.89768), 14.4535)
    return elem_max(a, b) * -1


def alpha088(d: Inputs):
    """min(rank(decay_linear(((rank(open) + rank(low)) - (rank(high) +
    rank(close))), 8.06882)), Ts_Rank(decay_linear(correlation(Ts_Rank(close,
    8.44728), Ts_Rank(adv60, 20.6966), 8.01266), 6.65053), 2.61957))

    The smaller of a decayed rank spread across open, low, high, and close, and
    a decayed close-versus-liquidity time-rank correlation.

    Why it matters: The first leg is a pure intraday-structure signal built
    only from the four OHLC ranks, which makes it unusually interpretable.
    """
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
    3.48158), 10.1466), 15.3012))

    Short-horizon low-versus-liquidity correlation minus an industry-neutral
    VWAP trend, both decayed and time-ranked. The 0.967285 blend of the low
    with itself reduces to the low, as printed.

    Why it matters: The difference form makes it a genuine spread trade between
    liquidity support and industry-relative price drift, and it was the
    strongest performer in this backtest.
    """
    a = ts_rank(decay_linear(correlation(
        d.low * 0.967285 + d.low * (1 - 0.967285), d.adv(10), 6.94279),
        5.51607), 3.79744)
    b = ts_rank(decay_linear(delta(indneutralize(d.vwap, d.industry), 3.48158),
                             10.1466), 15.3012)
    return a - b


def alpha090(d: Inputs):
    """((rank((close - ts_max(close, 4.66719)))^Ts_Rank(correlation(
    IndNeutralize(adv40, IndClass.subindustry), low, 5.38375), 3.21856)) *
    -1)

    The close's distance below its 5-day maximum, raised to the power of a
    subindustry-neutral liquidity-versus-low correlation, negated.

    Why it matters: Subindustry neutralisation is the finest partition
    available, which gives the cleanest peer-relative read of the three levels.
    """
    return (rank(d.close - ts_max(d.close, 4.66719))
            ** ts_rank(correlation(indneutralize(d.adv(40), d.subindustry),
                                   d.low, 5.38375), 3.21856)) * -1


def alpha091(d: Inputs):
    """((Ts_Rank(decay_linear(decay_linear(correlation(IndNeutralize(close,
    IndClass.industry), volume, 9.74928), 16.398), 3.83219), 4.8667) -
    rank(decay_linear(correlation(vwap, adv30, 4.01303), 2.6809))) * -1)

    Double-decayed industry-neutral close-volume correlation minus a decayed
    VWAP-liquidity correlation, negated.

    Why it matters: Applying decay twice smooths very heavily, so the alpha
    responds only to durable shifts rather than daily noise.
    """
    a = ts_rank(decay_linear(decay_linear(correlation(
        indneutralize(d.close, d.industry), d.volume, 9.74928),
        16.398), 3.83219), 4.8667)
    b = rank(decay_linear(correlation(d.vwap, d.adv(30), 4.01303), 2.6809))
    return (a - b) * -1


def alpha092(d: Inputs):
    """min(Ts_Rank(decay_linear(((((high + low) / 2) + close) < (low + open)),
    14.7221), 18.8683), Ts_Rank(decay_linear(correlation(rank(low),
    rank(adv30), 7.58555), 6.94024), 6.80584))

    The smaller of a decayed intraday-structure condition and a decayed
    low-versus-liquidity rank correlation.

    Why it matters: The first leg is a pure boolean about where the close sits
    relative to the low and open, which decay turns into a probability-like
    measure.
    """
    cond = (((d.high + d.low) / 2 + d.close) < (d.low + d.open)).astype(float)
    a = ts_rank(decay_linear(cond, 14.7221), 18.8683)
    b = ts_rank(decay_linear(correlation(rank(d.low), rank(d.adv(30)), 7.58555),
                             6.94024), 6.80584)
    return elem_min(a, b)


def alpha093(d: Inputs):
    """(Ts_Rank(decay_linear(correlation(IndNeutralize(vwap,
    IndClass.industry), adv81, 17.4193), 19.848), 7.54455) /
    rank(decay_linear(delta(((close * 0.524434) + (vwap * (1 - 0.524434))),
    2.77377), 16.2664)))

    Industry-neutral VWAP-versus-liquidity correlation divided by a decayed
    close/VWAP blend momentum.

    Why it matters: The ratio asks how much liquidity relationship you are
    getting per unit of price momentum, a crude signal-to-noise measure.
    """
    a = ts_rank(decay_linear(correlation(
        indneutralize(d.vwap, d.industry), d.adv(81), 17.4193), 19.848), 7.54455)
    b = rank(decay_linear(delta(d.close * 0.524434 + d.vwap * (1 - 0.524434),
                                2.77377), 16.2664))
    return a / b


def alpha094(d: Inputs):
    """((rank((vwap - ts_min(vwap, 11.5783)))^Ts_Rank(correlation(
    Ts_Rank(vwap, 19.6462), Ts_Rank(adv60, 4.02992), 18.0926), 2.70756)) *
    -1)

    VWAP's distance above its 12-day minimum, raised to the power of a
    VWAP-versus-liquidity time-rank correlation, negated.

    Why it matters: It conditions a range-position signal on whether liquidity
    is currently tracking price at all.
    """
    return (rank(d.vwap - ts_min(d.vwap, 11.5783))
            ** ts_rank(correlation(ts_rank(d.vwap, 19.6462),
                                   ts_rank(d.adv(60), 4.02992), 18.0926),
                       2.70756)) * -1


def alpha095(d: Inputs):
    """(rank((open - ts_min(open, 12.4105))) < Ts_Rank((rank(correlation(
    sum(((high + low) / 2), 19.1351), sum(adv40, 19.1351), 12.8742))^5),
    11.7584))

    Tests whether the open's distance from its 12-day minimum sits below a
    fifth-power ranked midpoint-versus-liquidity correlation.

    Why it matters: Raising the rank to the fifth power concentrates the signal
    sharply into the extreme tail of the correlation distribution.
    """
    return (rank(d.open - ts_min(d.open, 12.4105))
            < ts_rank(rank(correlation(ts_sum((d.high + d.low) / 2, 19.1351),
                                       ts_sum(d.adv(40), 19.1351),
                                       12.8742)) ** 5, 11.7584)).astype(float)


def alpha096(d: Inputs):
    """(max(Ts_Rank(decay_linear(correlation(rank(vwap), rank(volume),
    3.83878), 4.16783), 8.38151),
    Ts_Rank(decay_linear(Ts_ArgMax(correlation(Ts_Rank(close, 7.45404),
    Ts_Rank(adv60, 4.13242), 3.65459), 12.6556), 14.0365), 13.4143)) * -1)

    The larger of a decayed VWAP-volume rank correlation and the decayed
    recency of the peak close-versus-liquidity correlation, negated.

    Why it matters: The second leg uses argmax to ask when the relationship
    peaked, adding a timing dimension the other alphas lack.
    """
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
    Ts_Rank(adv60, 17.255), 4.97547), 18.5925), 15.7152), 6.71659)) * -1)

    Industry-neutral low/VWAP blend momentum minus a nested time-ranked
    low-versus-liquidity correlation, negated.

    Why it matters: The nested time-ranks measure the stability of the
    relationship rather than its level, which is a different question entirely.
    """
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
    rank(adv15), 20.8187), 8.62571), 6.95668), 8.07206)))

    Decayed VWAP-versus-short-liquidity correlation minus the decayed recency
    of the minimum open-versus-liquidity correlation.

    Why it matters: Contrasting a fast liquidity relationship with the timing
    of a slow one isolates changes in who is providing liquidity.
    """
    a = rank(decay_linear(correlation(d.vwap, ts_sum(d.adv(5), 26.4719),
                                      4.58418), 7.18088))
    b = rank(decay_linear(ts_rank(ts_argmin(correlation(
        rank(d.open), rank(d.adv(15)), 20.8187), 8.62571), 6.95668), 8.07206))
    return a - b


def alpha099(d: Inputs):
    """((rank(correlation(sum(((high + low) / 2), 19.8975), sum(adv60,
    19.8975), 8.8136)) < rank(correlation(low, volume, 6.28259))) * -1)

    Compares a cumulative midpoint-versus-liquidity correlation with the
    low-volume correlation, negated.

    Why it matters: Using summed inputs on one side and raw ones on the other
    keys the alpha on the mismatch between smoothed and instantaneous
    liquidity.
    """
    return (rank(correlation(ts_sum((d.high + d.low) / 2, 19.8975),
                             ts_sum(d.adv(60), 19.8975), 8.8136))
            < rank(correlation(d.low, d.volume, 6.28259))).astype(float) * -1


def alpha100(d: Inputs):
    """(0 - (1 * (((1.5 * scale(indneutralize(indneutralize(rank(((((close -
    low) - (high - close)) / (high - low)) * volume)), IndClass.subindustry),
    IndClass.subindustry))) - scale(indneutralize((correlation(close,
    rank(adv20), 5) - rank(ts_argmin(close, 30))), IndClass.subindustry))) *
    (volume / adv20))))

    Doubly industry-neutralised money flow minus a neutralised
    correlation-and-argmin term, all scaled by relative volume.

    Why it matters: It is the most elaborate formula in the set and the most
    deliberately sector-agnostic, aiming for a money-flow reversal that
    survives full industry neutralisation.
    """
    x = rank(((d.close - d.low) - (d.high - d.close)) / (d.high - d.low) * d.volume)
    a = 1.5 * scale(indneutralize(indneutralize(x, d.subindustry), d.subindustry))
    b = scale(indneutralize(correlation(d.close, rank(d.adv(20)), 5)
                            - rank(ts_argmin(d.close, 30)), d.subindustry))
    return 0 - ((a - b) * (d.volume / d.adv(20)))


def alpha101(d: Inputs):
    """((close - open) / ((high - low) + .001))

    Intraday return normalised by the day's range.

    Why it matters: It is the simplest alpha in the paper and a natural
    baseline, measuring conviction by how much of the available range the move
    actually captured.
    """
    return (d.close - d.open) / ((d.high - d.low) + 0.001)


ALL_ALPHAS = {i: globals()[f"alpha{i:03d}"] for i in range(1, 102)}


def compute_alpha(i: int, inputs: Inputs) -> pd.DataFrame:
    """Compute alpha #i, with +/-inf replaced by NaN."""
    out = ALL_ALPHAS[i](inputs)
    return out.replace([np.inf, -np.inf], np.nan)
