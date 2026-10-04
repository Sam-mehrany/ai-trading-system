"""Reference strategies: well-known, hand-written, used to prove the validation engine.

These come from public literature, not TradingView. They are the control group:
if the validation pipeline cannot tell a sound strategy from noise here, it cannot
judge harvested strategies either. None of them is expected to pass on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading import indicators as ta
from trading.strategies.base import Strategy


def chandelier_stop(df: pd.DataFrame, entry: pd.Series, length: int, mult: float) -> pd.Series:
    """Trailing stop at highest high - mult x ATR.

    After a pullback the chandelier can sit above the current price; on entry bars the
    initial stop is therefore capped at close - mult x ATR, or the trade would be
    stopped out at the next open.
    """
    rng = ta.atr(df, length)
    chandelier = ta.highest(df["high"], length) - mult * rng
    initial = np.minimum(chandelier, df["close"] - mult * rng)
    return chandelier.where(~entry, initial)


class BuyHold(Strategy):
    key = "buy_hold"
    name = "Buy & hold"
    category = "benchmark"
    description = "Enter at the start of the test window, hold to its end. The bar every strategy must clear."
    defaults: dict = {}

    def generate(self, df):
        # always "want in": the engine enters on the first bar of whatever window it runs
        return pd.DataFrame({"entry": pd.Series(True, index=df.index)})


class EmaCross(Strategy):
    key = "ema_cross"
    name = "EMA crossover"
    category = "trend"
    description = "Long when the fast EMA crosses above the slow EMA, flat on the cross back."
    defaults = {"fast": 20, "slow": 100}
    grid = {"fast": [10, 20, 50], "slow": [50, 100, 200]}

    @classmethod
    def valid(cls, p):
        return p["fast"] * 2 <= p["slow"]

    def generate(self, df):
        fast, slow = ta.ema(df["close"], self.params["fast"]), ta.ema(df["close"], self.params["slow"])
        return pd.DataFrame({"entry": ta.crossover(fast, slow), "exit": ta.crossunder(fast, slow)})


class DonchianBreakout(Strategy):
    key = "donchian_breakout"
    name = "Donchian breakout (turtle)"
    category = "breakout"
    description = ("Long on a close above the prior N-bar high, exit on a close below the prior "
                   "M-bar low; initial stop k x ATR below entry.")
    defaults = {"entry_len": 20, "exit_len": 10, "atr_mult": 2.0}
    grid = {"entry_len": [20, 55], "exit_len": [10, 20], "atr_mult": [2.0, 3.0]}

    @classmethod
    def valid(cls, p):
        return p["exit_len"] < p["entry_len"]

    def generate(self, df):
        p = self.params
        upper = ta.highest(df["high"], p["entry_len"]).shift(1)
        lower = ta.lowest(df["low"], p["exit_len"]).shift(1)
        rng = ta.atr(df, 20)
        return pd.DataFrame({
            "entry": df["close"] > upper,
            "exit": df["close"] < lower,
            "stop": df["close"] - p["atr_mult"] * rng,
        })

    def signals(self, df):
        # the ATR stop is an *initial* stop only; don't let it trail
        out = super().signals(df)
        out.loc[~out["entry"], "stop"] = np.nan
        return out


class Rsi2Reversion(Strategy):
    key = "rsi2_reversion"
    name = "RSI(2) pullback (Connors)"
    category = "mean_reversion"
    description = ("In an uptrend (close above long SMA), buy when short RSI is deeply oversold; "
                   "exit when close recovers above the 5-bar SMA.")
    defaults = {"rsi_len": 2, "entry_level": 10, "trend_len": 200, "exit_len": 5}
    grid = {"rsi_len": [2, 3], "entry_level": [5, 10, 15], "trend_len": [100, 200]}

    def generate(self, df):
        p = self.params
        c = df["close"]
        r = ta.rsi(c, p["rsi_len"])
        return pd.DataFrame({
            "entry": (c > ta.sma(c, p["trend_len"])) & (r < p["entry_level"]),
            "exit": c > ta.sma(c, p["exit_len"]),
        })


class BollingerReversion(Strategy):
    key = "bollinger_reversion"
    name = "Bollinger band reversion"
    category = "mean_reversion"
    description = "Buy a close below the lower band, exit at the middle band; ATR stop."
    defaults = {"length": 20, "mult": 2.0, "atr_mult": 3.0}
    grid = {"length": [20, 40], "mult": [2.0, 2.5], "atr_mult": [2.0, 3.0]}

    def generate(self, df):
        p = self.params
        basis, _, lower = ta.bollinger(df["close"], p["length"], p["mult"])
        entry = df["close"] < lower
        stop = (df["close"] - p["atr_mult"] * ta.atr(df, 14)).where(entry)
        return pd.DataFrame({"entry": entry, "exit": df["close"] > basis, "stop": stop})


class MacdTrend(Strategy):
    key = "macd_trend"
    name = "MACD with trend filter"
    category = "trend"
    description = "MACD crosses above its signal while price is above a long EMA; exit on the cross down."
    defaults = {"fast": 12, "slow": 26, "signal": 9, "trend_len": 200}
    grid = {"fast": [8, 12], "slow": [21, 26], "trend_len": [50, 200]}

    def generate(self, df):
        p = self.params
        line, sig, _ = ta.macd(df["close"], p["fast"], p["slow"], p["signal"])
        trend = df["close"] > ta.ema(df["close"], p["trend_len"])
        return pd.DataFrame({"entry": ta.crossover(line, sig) & trend, "exit": ta.crossunder(line, sig)})


class Supertrend(Strategy):
    key = "supertrend"
    name = "Supertrend"
    category = "trend"
    description = "Long when Supertrend flips up, the Supertrend line is the trailing stop, exit on flip down."
    defaults = {"factor": 3.0, "atr_period": 10}
    grid = {"factor": [2.0, 3.0, 4.0], "atr_period": [10, 14]}

    def generate(self, df):
        line, direction = ta.supertrend(df, self.params["factor"], self.params["atr_period"])
        up = direction == -1
        return pd.DataFrame({
            "entry": up & (direction.shift(1) == 1),
            "exit": direction == 1,
            "stop": line.where(up),
        })


class AdxTrend(Strategy):
    key = "adx_trend"
    name = "ADX / DMI trend"
    category = "trend"
    description = ("+DI crosses above -DI while ADX shows a trend; chandelier trailing stop, "
                   "exit when -DI takes over.")
    defaults = {"di_len": 14, "adx_level": 25, "chandelier_len": 22, "atr_mult": 3.0}
    grid = {"di_len": [14, 20], "adx_level": [20, 25, 30]}

    def generate(self, df):
        p = self.params
        plus, minus, adx = ta.dmi(df, p["di_len"], p["di_len"])
        entry = ta.crossover(plus, minus) & (adx > p["adx_level"])
        return pd.DataFrame({
            "entry": entry,
            "exit": ta.crossunder(plus, minus),
            "stop": chandelier_stop(df, entry, p["chandelier_len"], p["atr_mult"]),
        })


class SqueezeBreakout(Strategy):
    key = "squeeze_breakout"
    name = "Bollinger/Keltner squeeze breakout"
    category = "breakout"
    description = ("After volatility compresses (Bollinger bands inside Keltner channel), buy the "
                   "close above the upper band; exit below the middle; ATR stop.")
    defaults = {"length": 20, "bb_mult": 2.0, "kc_mult": 1.5, "lookback": 5, "atr_mult": 2.0}
    grid = {"kc_mult": [1.5, 2.0], "lookback": [3, 6], "atr_mult": [2.0, 3.0]}

    def generate(self, df):
        p = self.params
        basis, bb_up, bb_lo = ta.bollinger(df["close"], p["length"], p["bb_mult"])
        _, kc_up, kc_lo = ta.keltner(df, p["length"], p["kc_mult"], p["length"])
        squeeze = (bb_up < kc_up) & (bb_lo > kc_lo)
        recent_squeeze = squeeze.shift(1).rolling(p["lookback"], min_periods=1).max().fillna(0).astype(bool)
        entry = recent_squeeze & (df["close"] > bb_up)
        stop = (df["close"] - p["atr_mult"] * ta.atr(df, 14)).where(entry)
        return pd.DataFrame({"entry": entry, "exit": df["close"] < basis, "stop": stop})


class RocMomentum(Strategy):
    key = "roc_momentum"
    name = "Time-series momentum"
    category = "momentum"
    description = ("Long while N-bar rate of change is positive and price is above its EMA; "
                   "chandelier trailing stop.")
    defaults = {"roc_len": 50, "trend_len": 100, "atr_mult": 3.0}
    grid = {"roc_len": [20, 50, 90], "atr_mult": [3.0, 4.0]}

    def generate(self, df):
        p = self.params
        r = ta.roc(df["close"], p["roc_len"])
        above = df["close"] > ta.ema(df["close"], p["trend_len"])
        entry = ta.crossover(r, 0.0) & above
        return pd.DataFrame({
            "entry": entry,
            "exit": ta.crossunder(r, 0.0),
            "stop": chandelier_stop(df, entry, 22, p["atr_mult"]),
        })


BUILTINS: list[type[Strategy]] = [
    BuyHold, EmaCross, DonchianBreakout, Rsi2Reversion, BollingerReversion,
    MacdTrend, Supertrend, AdxTrend, SqueezeBreakout, RocMomentum,
]
