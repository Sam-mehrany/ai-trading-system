"""Prompt for Pine Script -> Python strategy translation."""

from __future__ import annotations

import inspect

from trading import indicators

EXAMPLE_PINE = '''//@version=5
strategy("EMA cross + ATR stop", overlay=true)
fastLen = input.int(20, "Fast")
slowLen = input.int(100, "Slow")
atrMult = input.float(2.0, "ATR mult")
fast = ta.ema(close, fastLen)
slow = ta.ema(close, slowLen)
if ta.crossover(fast, slow)
    strategy.entry("L", strategy.long)
    strategy.exit("SL", "L", stop=close - atrMult * ta.atr(14))
if ta.crossunder(fast, slow)
    strategy.close("L")
if ta.crossunder(fast, slow) and close < slow
    strategy.entry("S", strategy.short)
plot(fast)'''

EXAMPLE_PY = '''import numpy as np
import pandas as pd

from trading import indicators as ta
from trading.strategies.base import Strategy


class PortedStrategy(Strategy):
    key = "tv_example"
    name = "EMA cross + ATR stop"
    category = "trend"
    description = "Long on fast/slow EMA cross up with an initial ATR stop; exit on cross down. Short side dropped."
    defaults = {"fast_len": 20, "slow_len": 100, "atr_mult": 2.0}
    grid = {"fast_len": [10, 20], "slow_len": [50, 100, 200]}

    @classmethod
    def valid(cls, p):
        return p["fast_len"] < p["slow_len"]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        fast = ta.ema(df["close"], p["fast_len"])
        slow = ta.ema(df["close"], p["slow_len"])
        entry = ta.crossover(fast, slow)
        exit_ = ta.crossunder(fast, slow)   # the short entry also closes the long; already covered
        stop = (df["close"] - p["atr_mult"] * ta.atr(df, 14)).where(entry)  # initial stop only
        return pd.DataFrame({"entry": entry, "exit": exit_, "stop": stop}, index=df.index)'''

SYSTEM = """You translate TradingView Pine Script strategies into Python for a backtest engine.
You write correct, vectorised pandas code that follows the target interface exactly.
Output exactly one ```python code block and nothing else."""


def indicator_api() -> str:
    lines = []
    for name, fn in inspect.getmembers(indicators, inspect.isfunction):
        if name.startswith("_") or fn.__module__ != indicators.__name__:
            continue
        doc = (inspect.getdoc(fn) or "").split("\n")[0]
        lines.append(f"ta.{name}{inspect.signature(fn)}" + (f"  # {doc}" if doc else ""))
    lines.append("ta.mom = ta.change")
    return "\n".join(lines)


GUIDE = """## Target interface
```python
import numpy as np
import pandas as pd
from trading import indicators as ta
from trading.strategies.base import Strategy

class PortedStrategy(Strategy):
    key = "{key}"
    name = "..."             # the Pine title
    category = "..."         # trend / mean_reversion / breakout / momentum / volatility / other
    description = "..."      # one sentence; mention anything you had to simplify or drop
    defaults = {{...}}         # every input that affects signals, snake_case, Pine default value
    grid = {{...}}             # 1-3 key params x 2-3 values around the defaults (<= 12 combos), or {{}}

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        ...
        return pd.DataFrame({{"entry": ..., "exit": ..., "stop": ..., "target": ...}}, index=df.index)
```
`df` has float columns open, high, low, close, volume and a UTC DatetimeIndex, one row per bar.
Return only the columns you need; missing ones default to False / NaN.

## Engine semantics
- Signals are read at bar close and filled at the NEXT bar's open (Pine default).
- Long only, one position at a time, no pyramiding, full size.
- entry (bool): open a long. exit (bool): close it. Entries while already long are ignored.
- stop (price): on the entry bar = initial stop; on later bars = trailing update (the engine only raises it).
- target (price): take-profit, fixed at entry. Use NaN for "none".

## Pine -> Python
- close/open/high/low/volume -> df["close"] etc.; hl2 = (df["high"] + df["low"]) / 2; hlc3; ohlc4
- x[n] -> x.shift(n). NEVER shift by a negative number.
- ta.<fn>(...) -> ta.<fn>(...) with the signatures listed below (functions taking df need the frame)
- nz(x) -> x.fillna(0) (pandas, not ta); na(x) -> x.isna(); math.abs -> np.abs / .abs()
- forward fill: x.ffill(). NEVER bfill / fillna(method=...): bfill copies future values backwards
- a ? b : c -> pd.Series(np.where(a, b, c), index=df.index)   (or b.where(a, c))
- and / or / not -> & / | / ~ with parentheses around each comparison
- strategy.entry(id, strategy.long) under condition c -> entry = c
- strategy.close(id) / strategy.close_all() under condition c -> exit = c
- strategy.entry(id, strategy.short) under c -> exit |= c   (no shorts on spot; drop the short trade itself)
- strategy.exit(..., stop=s) -> stop = s ; limit=t -> target = t
- strategy.exit(..., loss=L, profit=P) are in ticks: stop = close - L * p["mintick"], target = close + P * p["mintick"],
  with defaults["mintick"] = 0.01 and a note in the description
- percentage stops based on strategy.position_avg_price -> use close on the entry bar: (df["close"] * (1 - pct)).where(entry)
- strategy.position_size > 0 guards: drop them, the engine tracks position state
- var / stateful logic or recursion: an explicit for-loop over numpy arrays is fine
- Backtest date-range inputs, plots, alerts, colours, labels, tables: ignore
- Pine inputs: input.int(14, "RSI Length") -> defaults["rsi_length"] = 14 -> p["rsi_length"]

## Rules
- Pandas Series are not booleans: never write `if series:` / `series and other`. Use & | ~, np.where,
  or a for-loop over `.to_numpy()` arrays when the logic is bar-by-bar.
- Only define valid() if it uses keys that exist in your own defaults.
- Imports: only numpy, pandas, math, `from trading import indicators as ta`, `from trading.strategies.base import Strategy`.
- No I/O, no printing, no eval, no private attributes.
- No lookahead: values at bar t may only use bars <= t. No negative shifts, no statistics over the whole series.

## Available indicators
{api}

## Example
Pine:
```pine
{ex_pine}
```
Python:
```python
{ex_py}
```"""


def build_prompt(key: str, title: str, source: str, analysis_note: str = "") -> str:
    guide = GUIDE.format(key=key, api=indicator_api(), ex_pine=EXAMPLE_PINE, ex_py=EXAMPLE_PY)
    note = f"\n\nStatic analysis notes: {analysis_note}" if analysis_note else ""
    return (f"{guide}\n\n## Your task\nTranslate this strategy (\"{title}\"). Use key = \"{key}\"."
            f"{note}\n\n```pine\n{source}\n```")


def repair_prompt(errors: list[str]) -> str:
    joined = "\n".join(f"- {e}" for e in errors)
    return (f"The code failed these automatic checks:\n{joined}\n\n"
            "Fix them and return the complete corrected code in one ```python block.")
