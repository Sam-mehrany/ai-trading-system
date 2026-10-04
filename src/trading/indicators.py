"""Technical indicators matching Pine Script v5 definitions.

Parity with TradingView matters: Pine strategies get ported to Python and their
trades are compared against TradingView's own trade list. So these follow Pine's
exact formulas: `ta.ema` is seeded with an SMA, `ta.rma` is Wilder's smoothing,
`ta.stdev` is the population standard deviation, and so on.

All functions are causal: the value at bar t uses bars <= t only.
"""

from __future__ import annotations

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
