"""Technical indicators matching Pine Script v5 definitions.

Parity with TradingView matters: Pine strategies get ported to Python and their
trades are compared against TradingView's own trade list. So these follow Pine's
exact formulas: `ta.ema` is seeded with an SMA, `ta.rma` is Wilder's smoothing,
`ta.stdev` is the population standard deviation, and so on.

All functions are causal: the value at bar t uses bars <= t only.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _seeded_ewm(x: pd.Series, alpha: float, length: int) -> pd.Series:
    """Pine-style exponential smoothing: first value is the SMA of the first `length` values."""
    x = x.astype(float)
    valid = x.first_valid_index()
    out = pd.Series(np.nan, index=x.index)
    if valid is None:
        return out
    start = x.index.get_loc(valid)
    if len(x) - start < length:
        return out
    seed_pos = start + length - 1
    s = x.copy()
    s.iloc[:seed_pos] = np.nan
    s.iloc[seed_pos] = x.iloc[start:seed_pos + 1].mean()
    # everything before the seed is NaN, so the recursion starts exactly at the SMA seed
    return s.ewm(alpha=alpha, adjust=False, ignore_na=True).mean()


def sma(x: pd.Series, length: int) -> pd.Series:
    return x.rolling(length, min_periods=length).mean()


def ema(x: pd.Series, length: int) -> pd.Series:
    return _seeded_ewm(x, 2.0 / (length + 1), length)


def rma(x: pd.Series, length: int) -> pd.Series:
    """Wilder's moving average (`ta.rma`)."""
    return _seeded_ewm(x, 1.0 / length, length)


def stdev(x: pd.Series, length: int) -> pd.Series:
    return x.rolling(length, min_periods=length).std(ddof=0)


def highest(x: pd.Series, length: int) -> pd.Series:
    return x.rolling(length, min_periods=length).max()


def lowest(x: pd.Series, length: int) -> pd.Series:
    return x.rolling(length, min_periods=length).min()


def roc(x: pd.Series, length: int) -> pd.Series:
    return 100 * (x - x.shift(length)) / x.shift(length)


def rsi(x: pd.Series, length: int) -> pd.Series:
    change = x.diff()
    up = rma(change.clip(lower=0), length)
    down = rma((-change).clip(lower=0), length)
    out = 100 - 100 / (1 + up / down)
    out = out.where(down != 0, 100.0).where(up != 0, 0.0)
    return out.where(up.notna() & down.notna())


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]
    return tr


def atr(df: pd.DataFrame, length: int) -> pd.Series:
    return rma(true_range(df), length)


def bollinger(x: pd.Series, length: int, mult: float) -> tuple[pd.Series, pd.Series, pd.Series]:
    basis = sma(x, length)
    dev = mult * stdev(x, length)
    return basis, basis + dev, basis - dev


def keltner(df: pd.DataFrame, length: int, mult: float, atr_length: int = 10):
    basis = ema(df["close"], length)
    rng = atr(df, atr_length)
    return basis, basis + mult * rng, basis - mult * rng


def macd(x: pd.Series, fast: int, slow: int, signal: int):
    line = ema(x, fast) - ema(x, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def dmi(df: pd.DataFrame, di_length: int, adx_smoothing: int):
    """Returns (+DI, -DI, ADX), as `ta.dmi`."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    plus_dm.iloc[0] = minus_dm.iloc[0] = np.nan
    tr = rma(true_range(df), di_length)
    plus = 100 * rma(plus_dm, di_length) / tr
    minus = 100 * rma(minus_dm, di_length) / tr
    total = (plus + minus).replace(0, 1)
    adx = 100 * rma((plus - minus).abs() / total, adx_smoothing)
    return plus, minus, adx


def supertrend(df: pd.DataFrame, factor: float, atr_period: int) -> tuple[pd.Series, pd.Series]:
    """Returns (supertrend line, direction) where direction -1 = uptrend, 1 = downtrend (Pine convention)."""
    hl2 = ((df["high"] + df["low"]) / 2).to_numpy()
    close = df["close"].to_numpy()
    rng = atr(df, atr_period).to_numpy()
    n = len(df)
    upper = hl2 + factor * rng
    lower = hl2 - factor * rng
    st = np.full(n, np.nan)
    direction = np.full(n, np.nan)
    for i in range(n):
        if np.isnan(rng[i]):
            continue
        if i > 0 and not np.isnan(st[i - 1]):
            lower[i] = lower[i] if (lower[i] > lower[i - 1] or close[i - 1] < lower[i - 1]) else lower[i - 1]
            upper[i] = upper[i] if (upper[i] < upper[i - 1] or close[i - 1] > upper[i - 1]) else upper[i - 1]
            if st[i - 1] == upper[i - 1]:
                direction[i] = -1 if close[i] > upper[i] else 1
            else:
                direction[i] = 1 if close[i] < lower[i] else -1
        else:
            direction[i] = 1
        st[i] = lower[i] if direction[i] == -1 else upper[i]
    return pd.Series(st, index=df.index), pd.Series(direction, index=df.index)


def crossover(a: pd.Series, b: pd.Series | float) -> pd.Series:
    b_prev = b.shift(1) if isinstance(b, pd.Series) else b
    return (a > b) & (a.shift(1) <= b_prev)


def crossunder(a: pd.Series, b: pd.Series | float) -> pd.Series:
    b_prev = b.shift(1) if isinstance(b, pd.Series) else b
    return (a < b) & (a.shift(1) >= b_prev)


# ---------------------------------------------------------------- more Pine built-ins


def change(x: pd.Series, length: int = 1) -> pd.Series:
    return x - x.shift(length)


mom = change


def cum(x: pd.Series) -> pd.Series:
    return x.fillna(0).cumsum()


def wma(x: pd.Series, length: int) -> pd.Series:
    w = np.arange(1, length + 1, dtype=float)
    return x.rolling(length, min_periods=length).apply(lambda a: np.dot(a, w) / w.sum(), raw=True)


def hma(x: pd.Series, length: int) -> pd.Series:
    return wma(2 * wma(x, int(length / 2)) - wma(x, length), int(math.floor(math.sqrt(length))))


def vwma(x: pd.Series, volume: pd.Series, length: int) -> pd.Series:
    return sma(x * volume, length) / sma(volume, length)


def cci(x: pd.Series, length: int) -> pd.Series:
    ma = sma(x, length)
    mad = x.rolling(length, min_periods=length).apply(lambda a: np.abs(a - a.mean()).mean(), raw=True)
    return (x - ma) / (0.015 * mad)


def stoch(source: pd.Series, high: pd.Series, low: pd.Series, length: int) -> pd.Series:
    lo, hi = lowest(low, length), highest(high, length)
    return 100 * (source - lo) / (hi - lo)


def mfi(source: pd.Series, volume: pd.Series, length: int) -> pd.Series:
    ch = source.diff()
    upper = (volume * source.where(ch > 0, 0.0)).rolling(length, min_periods=length).sum()
    lower = (volume * source.where(ch < 0, 0.0)).rolling(length, min_periods=length).sum()
    return 100 - 100 / (1 + upper / lower)


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    return (np.sign(close.diff()).fillna(0) * volume).cumsum()


def linreg(x: pd.Series, length: int, offset: int = 0) -> pd.Series:
    """`ta.linreg`: least-squares line over the last `length` bars, evaluated at length - 1 - offset."""
    t = np.arange(length, dtype=float)

    def fit(a):
        slope, intercept = np.polyfit(t, a, 1)
        return intercept + slope * (length - 1 - offset)

    return x.rolling(length, min_periods=length).apply(fit, raw=True)


def percentrank(x: pd.Series, length: int) -> pd.Series:
    """Percent of the previous `length` values that are <= the current one."""
    return x.rolling(length + 1, min_periods=length + 1).apply(
        lambda a: 100 * np.sum(a[:-1] <= a[-1]) / length, raw=True)


def pivothigh(x: pd.Series, left: int, right: int) -> pd.Series:
    """`ta.pivothigh`: reported `right` bars *after* the pivot (when it is confirmed),
    so it is causal. Value = the pivot's price, NaN elsewhere."""
    win = left + right + 1
    center = x.shift(right)
    is_pivot = x.rolling(win, min_periods=win).max() == center
    left_max = x.shift(right + 1).rolling(left, min_periods=left).max()
    return center.where(is_pivot & (center > left_max))


def pivotlow(x: pd.Series, left: int, right: int) -> pd.Series:
    win = left + right + 1
    center = x.shift(right)
    is_pivot = x.rolling(win, min_periods=win).min() == center
    left_min = x.shift(right + 1).rolling(left, min_periods=left).min()
    return center.where(is_pivot & (center < left_min))


def barssince(cond: pd.Series) -> pd.Series:
    cond = cond.fillna(False).astype(bool)
    pos = pd.Series(np.arange(len(cond), dtype=float), index=cond.index)
    last = pos.where(cond).ffill()
    return pos - last


def valuewhen(cond: pd.Series, source: pd.Series, occurrence: int = 0) -> pd.Series:
    cond = cond.fillna(False).astype(bool)
    hits = source.where(cond)
    vals = hits.dropna()
    shifted = vals.shift(occurrence) if occurrence else vals
    return shifted.reindex(source.index).ffill().where(cond.cumsum() > occurrence)


def sar(df: pd.DataFrame, start: float = 0.02, inc: float = 0.02, maximum: float = 0.2) -> pd.Series:
    """Parabolic SAR (`ta.sar`)."""
    high, low, close = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    n = len(df)
    out = np.full(n, np.nan)
    if n < 2:
        return pd.Series(out, index=df.index)
    up = close[1] > close[0]
    ep = high[1] if up else low[1]
    s = low[0] if up else high[0]
    af = start
    out[1] = s
    for i in range(2, n):
        s = s + af * (ep - s)
        if up:
            s = min(s, low[i - 1], low[i - 2])
            if low[i] < s:
                up, s, ep, af = False, ep, low[i], start
            elif high[i] > ep:
                ep, af = high[i], min(af + inc, maximum)
        else:
            s = max(s, high[i - 1], high[i - 2])
            if high[i] > s:
                up, s, ep, af = True, ep, high[i], start
            elif low[i] < ep:
                ep, af = low[i], min(af + inc, maximum)
        out[i] = s
    return pd.Series(out, index=df.index)


def vwap(source: pd.Series, volume: pd.Series) -> pd.Series:
    """`ta.vwap`: volume-weighted average price anchored to each session (UTC day for crypto)."""
    day = source.index.floor("D") if isinstance(source.index, pd.DatetimeIndex) else 0
    pv = (source * volume).groupby(day).cumsum()
    return pv / volume.groupby(day).cumsum()
