"""Strategy interface.

A strategy turns candles into per-bar *intentions*, evaluated at bar close:

    entry   bool   open a long at the next bar's open (ignored while in a position)
    exit    bool   close the long at the next bar's open
    stop    float  protective stop price (NaN = none). Read while flat: initial stop
                   for the entry. Read while in a position: trailing update; the
                   engine only ever *raises* a long stop, never lowers it.
    target  float  take-profit price (NaN = none), fixed at entry

The engine owns fills, costs and position state; strategies never see them. That
keeps strategies pure functions of market data, which is what makes walk-forward
testing and Pine -> Python ports checkable.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
import pandas as pd

SIGNAL_COLUMNS = ("entry", "exit", "stop", "target")


class Strategy(ABC):
    key: ClassVar[str]
    name: ClassVar[str]
    category: ClassVar[str]           # trend / mean_reversion / breakout / momentum / benchmark
    description: ClassVar[str]
    defaults: ClassVar[dict[str, Any]]
    grid: ClassVar[dict[str, list]] = {}   # search space for walk-forward optimisation

    def __init__(self, **params: Any):
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise ValueError(f"{self.key}: unknown params {sorted(unknown)}")
        self.params = {**self.defaults, **params}

    def __repr__(self) -> str:
        return f"{self.key}({', '.join(f'{k}={v}' for k, v in self.params.items())})"

    @classmethod
    def valid(cls, params: dict[str, Any]) -> bool:
        """Reject nonsensical grid combinations (e.g. fast >= slow)."""
        return True

    @classmethod
    def param_sets(cls) -> list[dict[str, Any]]:
        if not cls.grid:
            return [dict(cls.defaults)]
        keys = list(cls.grid)
        sets = []
        for combo in itertools.product(*(cls.grid[k] for k in keys)):
            p = {**cls.defaults, **dict(zip(keys, combo))}
            if cls.valid(p):
                sets.append(p)
        return sets

    @abstractmethod
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a frame indexed like df with any of SIGNAL_COLUMNS."""

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        raw = self.generate(df)
        out = pd.DataFrame(index=df.index)
        out["entry"] = raw.get("entry", pd.Series(False, index=df.index)).fillna(False).astype(bool)
        out["exit"] = raw.get("exit", pd.Series(False, index=df.index)).fillna(False).astype(bool)
        out["stop"] = raw.get("stop", pd.Series(np.nan, index=df.index)).astype(float)
        out["target"] = raw.get("target", pd.Series(np.nan, index=df.index)).astype(float)
        return out
