import numpy as np
import pandas as pd
import pytest

from trading.strategies import REGISTRY


@pytest.mark.parametrize("key", sorted(REGISTRY))
def test_no_lookahead(key, ohlcv):
    """Signals up to bar t must not change when later bars are appended."""
    cls = REGISTRY[key]
    full = cls().signals(ohlcv)
    for cut in (400, 900, 1300):
        part = cls().signals(ohlcv.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut], check_freq=False)


@pytest.mark.parametrize("key", sorted(REGISTRY))
def test_signal_frame_shape(key, ohlcv):
    sig = REGISTRY[key]().signals(ohlcv)
    assert list(sig.columns) == ["entry", "exit", "stop", "target"]
    assert sig["entry"].dtype == bool and sig["exit"].dtype == bool
    assert sig["entry"].any(), f"{key} never signals on 1500 random bars"


@pytest.mark.parametrize("key", sorted(REGISTRY))
def test_long_stops_are_below_price(key, ohlcv):
    sig = REGISTRY[key]().signals(ohlcv)
    stops = sig["stop"][sig["entry"]].dropna()
    assert (stops < ohlcv["close"][stops.index]).all()


def test_param_grids_are_valid():
    for cls in REGISTRY.values():
        sets = cls.param_sets()
        assert sets and all(cls.valid(p) for p in sets)
        assert len({tuple(sorted(p.items())) for p in sets}) == len(sets)


def test_unknown_param_rejected():
    with pytest.raises(ValueError):
        REGISTRY["ema_cross"](fats=10)
