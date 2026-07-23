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

    中文含义：过去5天内最大平方冲击的新近程度：下跌日用20日波动率、上涨日用价格本身作为冲击，横截面排名后减0.5居中。

    重要性：它锁定最近波动事件最新鲜的股票,捕捉个股波动率飙升后常见的短期反转。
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

    中文含义：两日成交量增速与当日开盘到收盘收益之间的6日相关性,取负号。

    重要性：当放量与日内上涨同步时,买盘拥挤且往往难以为继;负号押注其回吐。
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

    中文含义：开盘价横截面排名与成交量排名的10日相关性,取负。

    重要性：这是经典的量价背离检验:需要大成交量才能维持的上涨是脆弱的,因此偏好缩量上涨的股票。
    """
    return -1 * correlation(rank(d.open), rank(d.volume), 10)


def alpha004(d: Inputs):
    """(-1 * Ts_Rank(rank(low), 9))

    Where today's cross-sectional rank of the low sits within its own 9-day
    history, negated.

    Why it matters: A low that has climbed to the top of its recent range marks
    a stock that has run without pulling back, the classic setup for short-term
    mean reversion.

    中文含义：当日最低价的横截面排名在其自身9日历史中的位置,取负。

    重要性：最低价排名升至近期区间高位,说明股票只涨不回调,正是短期均值回归的典型入场点。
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

    中文含义：开盘价相对10日平均VWAP的偏离,再按收盘价距VWAP的远近缩放。

    重要性：它交易开盘价与真实成交价之间的错位,而当收盘远离VWAP时这种回归最强。
    """
    return rank(d.open - ts_sum(d.vwap, 10) / 10) * (-1 * rank(d.close - d.vwap).abs())


def alpha006(d: Inputs):
    """(-1 * correlation(open, volume, 10))

    Negated raw 10-day correlation between open and volume.

    Why it matters: As the unranked sibling of Alpha#3 it keeps raw magnitudes,
    so large and liquid moves dominate rather than being flattened by ranking.

    中文含义：开盘价与成交量的10日原始相关性,取负。

    重要性：作为Alpha#3的非排名版本,它保留原始量级,因此大额、高流动性的波动占主导而非被排名抹平。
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

    中文含义：放量日(成交量高于20日均量)时,反向操作按60日历史极端程度缩放的7日价格变化;否则持有平的空头。

    重要性：放量确认了走势是真实的,而异常幅度的真实走势恰恰最容易回撤。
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

    中文含义：5日价格之和与5日收益之和的乘积的10日变化,取负。

    重要性：这是动量的动量:它反向操作过去两周价格水平与收益活动同时加速的股票。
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

    中文含义：当过去5天单向运动时保留一日价格变化,否则反转。

    重要性：它把真实趋势与噪声区分开:趋势持续时顺势,盘面震荡时反向。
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

    中文含义：Alpha#9的4日版本,再经横截面排名。

    重要性：更短的窗口让趋势与噪声的判别更灵敏,排名则让不同波动率股票间的输出可比。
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

    中文含义：VWAP减收盘价价差的3日最高与最低之和,乘以成交量的3日变化。

    重要性：VWAP与收盘价的价差衡量日内买卖压力,成交量项则揭示这种压力是否有说服力。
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

    中文含义：一日价格反转,方向由成交量升降决定。

    重要性：这是放量确认短期反转最纯粹的表达:伴随放量的走势最可能回撤。
    """
    return sign(delta(d.volume, 1)) * (-1 * delta(d.close, 1))


def alpha013(d: Inputs):
    """(-1 * rank(covariance(rank(close), rank(volume), 5)))

    Negated rank of the 5-day covariance between ranked close and ranked
    volume.

    Why it matters: Co-movement of price and volume marks crowded positioning,
    and crowded moves are the ones that eventually unwind.

    中文含义：排名后收盘价与排名后成交量的5日协方差之排名,取负。

    重要性：价量共动标志着仓位拥挤,而拥挤的走势终将平仓解套。
    """
    return -1 * rank(covariance(rank(d.close), rank(d.volume), 5))


def alpha014(d: Inputs):
    """((-1 * rank(delta(returns, 3))) * correlation(open, volume, 10))

    Three-day return acceleration combined with the 10-day open-volume
    correlation.

    Why it matters: Pairing a stock's rate of change of returns with its
    price-volume structure flags names accelerating into heavy participation, a
    classic exhaustion signature.

    中文含义：三日收益加速度与10日开盘-成交量相关性的组合。

    重要性：把股票收益的变化率与其量价结构配对,标记出在放量参与中加速的股票——经典的衰竭特征。
    """
    return -1 * rank(delta(d.returns, 3)) * correlation(d.open, d.volume, 10)


def alpha015(d: Inputs):
    """(-1 * sum(rank(correlation(rank(high), rank(volume), 3)), 3))

    Three-day sum of the ranked 3-day correlation between ranked high and
    ranked volume, negated.

    Why it matters: Summing keeps the signal alive only where high-volume
    strength has persisted for several days, which is where the reversal odds
    are best.

    中文含义：排名后最高价与排名后成交量的3日相关性之排名的3日之和,取负。

    重要性：求和使信号仅在放量强势持续数日处保留,而那正是反转胜算最高之处。
    """
    return -1 * ts_sum(rank(correlation(rank(d.high), rank(d.volume), 3)), 3)


def alpha016(d: Inputs):
    """(-1 * rank(covariance(rank(high), rank(volume), 5)))

    Negated rank of the 5-day covariance between ranked high and ranked volume.

    Why it matters: It applies the crowding logic of Alpha#13 to the day's
    high, so it keys on intraday buying extremes rather than closing levels.

    中文含义：排名后最高价与排名后成交量的5日协方差之排名,取负。

    重要性：它把Alpha#13的拥挤逻辑用于当日最高价,因此聚焦日内买盘极值而非收盘水平。
    """
    return -1 * rank(covariance(rank(d.high), rank(d.volume), 5))


def alpha017(d: Inputs):
    """(((-1 * rank(ts_rank(close, 10))) * rank(delta(delta(close, 1), 1))) *
    rank(ts_rank((volume / adv20), 5)))

    Product of the price's position in its 10-day range, its two-day
    acceleration, and its relative volume.

    Why it matters: Demanding three independent confirmations of overextension
    before taking a position sharply raises the precision of the reversal call.

    中文含义：价格在10日区间中的位置、其两日加速度、其相对成交量三者的乘积。

    重要性：在建仓前要求三个独立的超买确认,大幅提升了反转判断的精度。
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

    中文含义：日内实体波动率加当日实体再加10日收盘-开盘相关性之排名,取负。

    重要性：它把不稳定的日内行为视为红旗,因为开收实体紊乱的股票往往表现不佳。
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

    中文含义：反转7日价格变化,再按250日累计收益的排名缩放。

    重要性：它刻意融合不同期限:在反向操作过去一周的同时,仍尊重股票的一年动量位置。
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

    中文含义：开盘缺口相对昨日最高、收盘、最低价三者的乘积。

    重要性：跳空高于全部三个前参考位的股票隐含了过多隔夜消息,而隔夜缺口极易均值回归。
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

    中文含义：类布林带规则:2日均线高于8日均线加一倍标准差时做空,镜像情形做多,否则退回相对成交量检验。

    重要性：这是一套完整自洽的均值回归系统,带波动率缩放的通道和用于模糊中段的流动性决胜项。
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

    中文含义：放量相关性的5日变化,再按20日价格波动率缩放,取负。

    重要性：量价关系的改变预示着regime切换,波动率缩放则把赌注集中在这种切换最要紧之处。
    """
    return -1 * delta(correlation(d.high, d.volume, 5), 5) * rank(stddev(d.close, 20))


def alpha023(d: Inputs):
    """(((sum(high, 20) / 20) < high) ? (-1 * delta(high, 2)) : 0)

    When today's high exceeds the 20-day average high, fade the two-day change
    in highs; otherwise stay flat.

    Why it matters: It is a targeted breakout fade that only fires once a stock
    has genuinely extended above its recent ceiling.

    中文含义：当日最高价超过20日均高时,反向操作最高价的两日变化;否则保持平仓。

    重要性：这是一个定向的突破反向策略,仅在股票真正突破近期上沿后才触发。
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

    中文含义：在100日均价漂移小于5%的regime下,反向操作距100日低点的距离;否则反向操作3日变化。

    重要性：显式的regime开关在平静市中运用长周期回归,在趋势市中运用短周期回归。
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

    中文含义：负收益、成交额、VWAP与最高价到收盘距离四者乘积的排名。

    重要性：它按流动性以及股票相对最高价收得多弱来加权反转,偏好尾盘走弱的大盘流动股。
    """
    return rank(-1 * d.returns * d.adv(20) * d.vwap * (d.high - d.close))


def alpha026(d: Inputs):
    """(-1 * ts_max(correlation(ts_rank(volume, 5), ts_rank(high, 5), 5), 3))

    Negated 3-day maximum of the 5-day correlation between time-ranked volume
    and time-ranked high.

    Why it matters: Taking the maximum makes it fire on the single most crowded
    day in the window rather than on an average that would dilute it.

    中文含义：时序排名后成交量与时序排名后最高价的5日相关性之3日最大值,取负。

    重要性：取最大值使其在窗口内最拥挤的那一天触发,而非被均值稀释。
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

    中文含义：依据成交量-VWAP相关性的排名后2日均值是否超过0.5,给出二元的做空或做多。

    重要性：把嘈杂的连续信号压成干净的、美元中性的抛硬币,恰恰在底层相关性不稳定时最稳健。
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

    中文含义：20日成交量对最低价的相关性,与当日中点减收盘价之差的缩放组合。

    重要性：收盘低于当日中点即为日内走弱,缩放到单位敞口使其可与其他alpha直接比较。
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

    中文含义：对5日价格变化施加深度嵌套的排名、缩放和对数链,再加上时序排名的滞后6日收益。

    重要性：反复排名和对数压缩碾平了离群值,从原本嘈杂的输入中产出异常稳健的反转信号。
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

    中文含义：1减去过去三日上涨日计数的排名,再按5日与20日成交量之比缩放。

    重要性：连续上涨日诱发反转,成交量比则确认参与度在连涨中是否真正扩张。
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

    中文含义：衰减的10日反转、3日反转、以及12日量-低相关性符号三者之和。

    重要性：把多个衰减长度融进一个复合信号,分散了押注任一单一回看周期的择时风险。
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

    中文含义：七日均值回归,加上VWAP与滞后5日收盘价的230日相关性的20倍缩放。

    重要性：对长周期项的高权重使其成为罕见的领先-滞后alpha,追猎缓慢持久的关系而非快速回弹。
    """
    return (scale(ts_mean(d.close, 7) - d.close)
            + 20 * scale(correlation(d.vwap, delay(d.close, 5), 230)))


def alpha033(d: Inputs):
    """rank((-1 * ((1 - (open / close))^1)))

    Rank of the open-to-close intraday return.

    Why it matters: It is the simplest possible statement of intraday direction
    and serves as the baseline against which the elaborate intraday alphas
    should be judged.

    中文含义：开盘到收盘日内收益的排名。

    重要性：这是日内方向最简单的表述,可作为衡量那些精巧日内alpha的基准。
    """
    return rank(-1 * (1 - d.open / d.close))


def alpha034(d: Inputs):
    """rank(((1 - rank((stddev(returns, 2) / stddev(returns, 5)))) + (1 -
    rank(delta(close, 1)))))

    Combines the ratio of 2-day to 5-day return volatility with a one-day
    reversal.

    Why it matters: It seeks stocks whose short-term volatility is subsiding
    after a decline, the stabilisation that typically precedes a bounce.

    中文含义：2日与5日收益波动率之比,与一日反转的组合。

    重要性：它寻找下跌后短期波动率正在消退的股票——那种通常先于反弹的企稳。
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

    中文含义：高时序排名成交量,乘以价格区间排名和32日收益排名的低读数。

    重要性：这是教科书式的吸筹特征:大成交量却尚未获得任何价格回报。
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

    中文含义：日内实体对滞后成交量、开收价差、滞后收益、VWAP-流动性相关性、及相对200日均值偏离的五项加权组合。

    重要性：在本合集中它独一无二地使用显式拟合权重,因此更像一个微型多因子模型而非单一想法。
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

    中文含义：昨日日内实体与收盘价的200日相关性,加上当日实体。

    重要性：它检验股票的开收模式历来是否持续含有信息,再据此历史仅交易当日实体。
    """
    return rank(correlation(delay(d.open - d.close, 1), d.close, 200)) + rank(d.open - d.close)


def alpha038(d: Inputs):
    """((-1 * rank(Ts_Rank(close, 10))) * rank((close / open)))

    Negated price position in the 10-day range multiplied by the close-to-open
    ratio.

    Why it matters: It doubly penalises stocks that are both near the top of
    their recent range and closed strongly, which is the most overextended
    cohort.

    中文含义：10日区间价格位置取负,乘以收盘/开盘比。

    重要性：它对既处于近期区间高位又强势收盘的股票双重惩罚,那正是最超买的一档。
    """
    return -1 * rank(ts_rank(d.close, 10)) * rank(d.close / d.open)


def alpha039(d: Inputs):
    """((-1 * rank((delta(close, 7) * (1 - rank(decay_linear((volume / adv20),
    9)))))) * (1 + rank(sum(returns, 250))))

    Seven-day reversal damped by decayed relative volume and amplified by the
    ranked 250-day return.

    Why it matters: It encodes the insight that reversals are strongest when
    the original move was never confirmed by volume.

    中文含义：7日反转,被衰减的相对成交量抑制,并被排名后的250日收益放大。

    重要性：它编码了这样的洞见:当原始走势从未被成交量确认时,反转最强。
    """
    return (-1 * rank(delta(d.close, 7) * (1 - rank(decay_linear(d.volume / d.adv(20), 9))))
            * (1 + rank(ts_sum(d.returns, 250))))


def alpha040(d: Inputs):
    """((-1 * rank(stddev(high, 10))) * correlation(high, volume, 10))

    Negated rank of 10-day high volatility multiplied by the high-volume
    correlation.

    Why it matters: Charging an explicit penalty for volatility while retaining
    the crowding signal tilts the book toward calmer names.

    中文含义：10日最高价波动率的排名取负,乘以最高价-成交量相关性。

    重要性：对波动率收取显式惩罚同时保留拥挤信号,使组合向更平静的股票倾斜。
    """
    return -1 * rank(stddev(d.high, 10)) * correlation(d.high, d.volume, 10)


def alpha041(d: Inputs):
    """(((high * low)^0.5) - vwap)

    The geometric mid-price minus VWAP.

    Why it matters: It reveals whether volume-weighted trading occurred above
    or below the geometric centre of the range, i.e. which side was the more
    aggressive.

    中文含义：几何中间价减VWAP。

    重要性：它揭示成交量加权的交易发生在区间几何中心之上还是之下,即哪一方更激进。
    """
    return (d.high * d.low) ** 0.5 - d.vwap


def alpha042(d: Inputs):
    """(rank((vwap - close)) / rank((vwap + close)))

    Rank of the VWAP-close gap divided by the rank of their sum.

    Why it matters: Normalising by the price level makes the intraday
    dislocation comparable between high-priced and low-priced stocks.

    中文含义：VWAP-收盘价差的排名除以两者之和的排名。

    重要性：按价格水平归一化,使日内错位在高价股和低价股之间可比。
    """
    return rank(d.vwap - d.close) / rank(d.vwap + d.close)


def alpha043(d: Inputs):
    """(ts_rank((volume / adv20), 20) * ts_rank((-1 * delta(close, 7)), 8))

    Time-ranked relative volume multiplied by the time-ranked 7-day reversal.

    Why it matters: Requiring elevated relative volume before taking the
    reversal filters out aimless drift in quiet names.

    中文含义：时序排名的相对成交量,乘以时序排名的7日反转。

    重要性：在采取反转前要求相对成交量升高,过滤掉平静股票中漫无目的的漂移。
    """
    return ts_rank(d.volume / d.adv(20), 20) * ts_rank(-1 * delta(d.close, 7), 8)


def alpha044(d: Inputs):
    """(-1 * correlation(high, rank(volume), 5))

    Negated 5-day correlation between the high and ranked volume.

    Why it matters: It is a compact price-volume divergence test that uses the
    day's high rather than the open as its price anchor.

    中文含义：最高价与排名后成交量的5日相关性,取负。

    重要性：这是一个紧凑的量价背离检验,以当日最高价而非开盘价作为价格锚。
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

    中文含义：滞后收盘价的20日均值排名、2日价量相关性、以及5日与20日价格和的相关性三者乘积,取负。

    重要性：末项衡量短、长周期趋势是否一致,故该alpha反向操作两周期已收敛的股票。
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

    中文含义：对过去20天价格路径曲率的三向开关。

    重要性：衡量加速度而非方向,使其能区分仍在积累的趋势与悄然见顶的趋势。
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

    中文含义：反价格加权的相对成交量乘以最高-收盘位置,再减5日VWAP变化。

    重要性：1/close项刻意向低价股倾斜,在那里同样的资金流会把价格推动得更远。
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

    中文含义：行业中性化的日价格变化自相关,除以250日实现方差。

    重要性：剔除板块效应并按风险归一,分离出个股相对同侪的自身收益序列依赖。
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

    中文含义：当20日价格路径急剧减速至-0.1以下时做多,否则反向操作一日变化。

    重要性：这是Alpha#46的阈值变体,仅在显著向下突破后才采取逆向做多。
    """
    x = ((delay(d.close, 20) - delay(d.close, 10)) / 10
         - (delay(d.close, 10) - d.close) / 10)
    return where(x < -0.1, 1.0, -1 * (d.close - delay(d.close, 1)))


def alpha050(d: Inputs):
    """(-1 * ts_max(rank(correlation(rank(volume), rank(vwap), 5)), 5))

    Negated 5-day maximum of the ranked volume-VWAP rank correlation.

    Why it matters: Using the maximum over the window makes it fire at peak
    crowding, the moment of greatest reversal potential.

    中文含义：排名后量-VWAP排名相关性的5日最大值,取负。

    重要性：使用窗口内最大值使其在拥挤峰值——反转潜力最大的时刻——触发。
    """
    return -1 * ts_max(rank(correlation(rank(d.volume), rank(d.vwap), 5)), 5)


def alpha051(d: Inputs):
    """(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) -
    close) / 10)) < (-1 * 0.05)) ? 1 : ((-1 * 1) * (close - delay(close,
    1))))

    The same deceleration rule as Alpha#49 but with a looser -0.05 threshold.

    Why it matters: Having both thresholds available lets a portfolio tune how
    sensitive it wants to be to trend breaks.

    中文含义：与Alpha#49相同的减速规则,但阈值放宽为-0.05。

    重要性：同时提供两个阈值,让组合调节其对趋势断裂的敏感度。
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

    中文含义：过去一周5日低点的变化,乘以排名后的240日减20日收益,再乘以时序排名成交量。

    重要性：收益项本质上是经典的12个月减1个月动量,这里与支撑位突破和成交量确认结合。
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

    中文含义：收盘价在最低-最高之间位置的9日变化,取负。

    重要性：收盘位置在区间内的稳步恶化,早在价格水平本身显现之前就揭示了需求转弱。
    """
    return -1 * delta(((d.close - d.low) - (d.high - d.close)) / (d.close - d.low), 9)


def alpha054(d: Inputs):
    """((-1 * ((low - close) * (open^5))) / ((low - high) * (close^5)))

    Close position within the range, with the open and close raised to the
    fifth power.

    Why it matters: The high exponents sharply amplify the open-versus-close
    relationship, turning a mild intraday tilt into a decisive signal.

    中文含义：收盘价在区间内的位置,开盘价与收盘价取五次方。

    重要性：高次方大幅放大开收关系,把温和的日内倾斜变成决定性信号。
    """
    return (-1 * (d.low - d.close) * d.open ** 5) / ((d.low - d.high) * d.close ** 5)


def alpha055(d: Inputs):
    """(-1 * correlation(rank(((close - ts_min(low, 12)) / (ts_max(high, 12) -
    ts_min(low, 12)))), rank(volume), 6))

    Negated 6-day correlation between the ranked 12-day stochastic oscillator
    and ranked volume.

    Why it matters: It imports a classic overbought/oversold technical
    indicator into the framework and fades it only when volume agrees.

    中文含义：排名后的12日随机指标与排名后成交量的6日相关性,取负。

    重要性：它把经典的超买/超卖技术指标引入框架,仅在成交量认同时才反向操作。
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

    中文含义：10日收益与加权四日收益之比,乘以市值加权收益,取负。

    重要性：这是唯一使用市值的alpha,赋予它独特的规模倾斜,押注反对大盘股驱动的短期收益。
    """
    return 0 - (rank(ts_sum(d.returns, 10) / ts_sum(ts_sum(d.returns, 2), 3))
                * rank(d.returns * d.cap))


def alpha057(d: Inputs):
    """(0 - (1 * ((close - vwap) / decay_linear(rank(ts_argmax(close, 30)),
    2))))

    Close-minus-VWAP divided by the decayed recency of the 30-day price peak.

    Why it matters: The same intraday dislocation is treated as far more
    significant when the stock's 30-day high is stale rather than freshly set.

    中文含义：收盘减VWAP,除以30日价格峰值的衰减新近度。

    重要性：当股票的30日高点是陈旧而非新创时,同样的日内错位被视为重要得多。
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

    中文含义：板块中性化的VWAP与成交量相关,再衰减和时序排名,取负。

    重要性：先按板块中性化,确保所测的量价拥挤是个股特有而非整个板块齐动。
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

    中文含义：Alpha#58的行业中性对应版,窗口更长。0.728317的VWAP自我混合退化为纯VWAP,此处照论文原样保留。

    重要性：行业是比板块更细的划分,故它移除更多共同变化,留下更干净的特质信号。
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

    中文含义：成交量加权的收盘区间位置,对照10日高点的新近度,取负。

    重要性：它把类Chaikin资金流指标与峰值新近度结合,故资金流仅在股票尚未创新高时才计入。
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

    中文含义：检验VWAP高于其16日低点的距离是否小于其与180日成交量的相关性。

    重要性：它挑出仍近低位、但价格与流动性紧密同步的股票——一种价值与流动性的交互。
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

    中文含义：将VWAP对累计流动性的相关性,与开盘价相对当日中点和最高价的排名检验相比较,取负。

    重要性：它寻找流动性驱动定价与当日自身日内结构之间的背离。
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

    中文含义：行业中性化的衰减收盘动量,减去衰减的VWAP/开盘混合对长周期成交量的相关性。

    重要性：它把股票的行业相对趋势与仅仅是流动性副产品的走势分离开。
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

    中文含义：将长窗口开盘/最低混合对120日流动性的相关性,与中点/VWAP混合的短期变化相比较,取负。

    重要性：把缓慢的流动性关系与快速的价格变化对照,让该alpha交易两者之间的差距。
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

    中文含义：将开盘/VWAP混合对60日流动性的相关性,与开盘价距其13日最小值的距离相比较,取负。

    重要性：加入显式的距近期地板距离项,使流动性信号取决于股票在区间中的位置。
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

    中文含义：衰减的VWAP动量,加上时序排名、区间归一化的低点对VWAP项,取负。0.96633的低点自我混合退化为最低价,照原样保留。

    重要性：它在反向操作VWAP趋势的同时,考虑最低价相对当日中心的位置。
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

    中文含义：最高价距其2日最小值的距离,取板块中性VWAP对次行业中性流动性相关性的幂,取负。

    重要性：幂的形式让行业中性相关性能放大或抑制价格扩张,而非仅仅相加。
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

    中文含义：将时序排名的最高价-流动性相关性,与收盘/最低混合的变化相比较,取负。

    重要性：其15日的短流动性窗口使它对谁在实际交易该股的近期变化敏感。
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

    中文含义：行业中性VWAP变化的极值,取收盘/VWAP对流动性相关性的幂,取负。

    重要性：先行业中性化再取极值,确保所测的离群值确属个股特有。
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

    中文含义：一日VWAP变化,取行业中性收盘对50日流动性相关性的幂,取负。

    重要性：把最快的价格信号与缓慢的结构信号配对,意味着快速走势按持久关系加权。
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

    中文含义：衰减的收盘-长流动性相关性与衰减的低+开-两倍VWAP项平方排名,取两者较大值。

    重要性：取最大值使其机会主义,在两个不相关效应中哪个最强就触发哪个。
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

    中文含义：衰减的中点-流动性相关性与衰减的VWAP-成交量排名相关性之比。

    重要性：把两种量价关系表达为比率,衡量当前哪个周期占主导。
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

    中文含义：衰减的VWAP动量与衰减的归一化开/低变化,取较大值,取负。

    重要性：反向操作两个动量表达中较强的那个,对冲了预先选错价格代理的风险。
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

    中文含义：将收盘-累计流动性相关性,与高/VWAP混合对成交量的相关性相比较,取负。

    重要性：它把缓慢的求和流动性指标与快速的排名指标直接对立,交易两者的分歧。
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

    中文含义：检验VWAP-成交量相关性是否低于低点-流动性排名相关性。

    重要性：作为少数仍为正号的alpha之一,它偏好流动性跟随最低价而非成交价的股票。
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

    中文含义：衰减的VWAP动量与板块中性低点-流动性相关性,取较大值,取负。

    重要性：板块中性的一支确保流动性信号不是伪装的板块轮动。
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

    中文含义：衰减的中点-最高错位与衰减的中点-流动性相关性,取较小值。

    重要性：取最小值使其刻意保守,要求两个效应同时存在才加大仓位。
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

    中文含义：低/VWAP混合对累计流动性的相关性,取VWAP-成交量排名相关性的幂。

    重要性：幂运算把长周期流动性关系与短期关系耦合,故二者须一致才能产生大信号。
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

    中文含义：将板块中性收盘/开盘混合变化,与VWAP对150日流动性的相关性相比较。

    重要性：它使用本集中最长的流动性窗口之一,瞄准缓慢的机构吸筹。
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

    中文含义：行业中性开盘/最高混合变化的符号,取最高价对10日流动性相关性的幂,取负。

    重要性：把价格项化简为其符号,完全丢弃量级,使该alpha对离群值稳健。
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

    中文含义：将VWAP-流动性相关性排名的对数乘积,与VWAP-成交量排名相关性相比较,取负。

    重要性：先乘积后对数的构造奖励跨多日持续的流动性关系,而非只飙一次的。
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

    中文含义：衰减的一日开盘动量与衰减的板块中性成交量对开盘相关性,取较小值。0.634196的开盘自我混合退化为开盘价,照原样保留。

    重要性：按板块中性化成交量,把单一股票中真正异常的参与从全市场活动中分离。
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

    中文含义：滞后的归一化区间乘以成交量排名的平方,除以当前区间比VWAP-收盘价差。

    重要性：除以VWAP-收盘错位使其成为波动率缩放的反转,随日内价差收窄而增大。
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

    中文含义：VWAP低于其15日最大值距离的时序排名,取5日收盘变化的幂。

    重要性：独特之处在于幂本身就是价格变化,故近期动量控制VWAP回撤被表达的激进程度。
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

    中文含义：高/收盘混合对30日流动性的相关性,取中点对成交量时序排名相关性的幂。

    重要性：由于两支都是相关性,该alpha仅在两个独立量价关系一致时才达到极值。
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

    中文含义：将时序排名的收盘-累计流动性相关性,与排名后的收盘减VWAP价差相比较,取负。

    重要性：它把缓慢的流动性关系与当日自身的日内错位直接对立。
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

    中文含义：衰减的收盘/VWAP混合变化与衰减的行业中性流动性-收盘相关性绝对值,取较大值,取负。

    重要性：取绝对值意味着关系的强度重要,而其方向被刻意忽略。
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

    中文含义：跨开、低、高、收的衰减排名价差,与衰减的收盘-流动性时序排名相关性,取较小值。

    重要性：第一支是仅由OHLC四个排名构成的纯日内结构信号,因此格外可解释。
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

    中文含义：短周期低点-流动性相关性,减去行业中性VWAP趋势,二者均衰减并时序排名。0.967285的低点自我混合退化为最低价,照原样保留。

    重要性：差值形式使其成为流动性支撑与行业相对价格漂移之间真正的价差交易,也是本次回测表现最强者。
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

    中文含义：收盘价低于其5日最大值的距离,取次行业中性流动性对最低价相关性的幂,取负。

    重要性：次行业中性化是可用的最细划分,给出三个层级中最干净的同侪相对读数。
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

    中文含义：双重衰减的行业中性收盘-成交量相关性,减去衰减的VWAP-流动性相关性,取负。

    重要性：两次施加衰减平滑得极重,故该alpha仅对持久的转变而非日常噪声作出反应。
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

    中文含义：衰减的日内结构条件与衰减的低点-流动性排名相关性,取较小值。

    重要性：第一支是关于收盘相对最低价和开盘位置的纯布尔量,衰减把它变成类概率的度量。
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

    中文含义：行业中性VWAP-流动性相关性,除以衰减的收盘/VWAP混合动量。

    重要性：该比率追问每单位价格动量能换来多少流动性关系,是一种粗略的信噪比信号。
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

    中文含义：VWAP高于其12日最小值的距离,取VWAP-流动性时序排名相关性的幂,取负。

    重要性：它把区间位置信号取决于流动性当前是否在跟随价格。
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

    中文含义：检验开盘价距其12日最小值的距离,是否低于五次方的排名中点-流动性相关性。

    重要性：把排名取五次方,使信号急剧集中到相关性分布的极端尾部。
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

    中文含义：衰减的VWAP-成交量排名相关性与峰值收盘-流动性相关性的衰减新近度,取较大值,取负。

    重要性：第二支用argmax追问关系何时见顶,增加了其他alpha所缺的择时维度。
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

    中文含义：行业中性低/VWAP混合动量,减去嵌套时序排名的低点-流动性相关性,取负。

    重要性：嵌套的时序排名衡量关系的稳定性而非其水平,是完全不同的问题。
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

    中文含义：衰减的VWAP-短流动性相关性,减去最小开盘-流动性相关性的衰减新近度。

    重要性：把快速流动性关系与缓慢关系的择时对照,分离出谁在提供流动性的变化。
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

    中文含义：将累计中点-流动性相关性,与低点-成交量相关性相比较,取负。

    重要性：一侧用求和输入、另一侧用原始输入,使该alpha聚焦于平滑与瞬时流动性之间的错配。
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

    中文含义：双重行业中性化的资金流,减去中性化的相关性与argmin项,全部按相对成交量缩放。

    重要性：它是本集中最精巧的公式,也最刻意板块无关,追求一个能挺过完整行业中性化的资金流反转。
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

    中文含义：按当日区间归一化的日内收益。

    重要性：它是论文中最简单的alpha,可作自然基准,以走势实际捕获了多少可用区间来衡量信念强度。
    """
    return (d.close - d.open) / ((d.high - d.low) + 0.001)


ALL_ALPHAS = {i: globals()[f"alpha{i:03d}"] for i in range(1, 102)}


def compute_alpha(i: int, inputs: Inputs) -> pd.DataFrame:
    """Compute alpha #i, with +/-inf replaced by NaN."""
    out = ALL_ALPHAS[i](inputs)
    return out.replace([np.inf, -np.inf], np.nan)
