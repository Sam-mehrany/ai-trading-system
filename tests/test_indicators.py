import numpy as np
import pandas as pd
import pytest

from trading import indicators as ta

# Wilder's RSI(14) textbook series. Published tables (e.g. StockCharts: 70.53) round the
# intermediate averages; exact: gains 3.34/14, losses 1.40/14 -> RSI 70.464.
CLOSES = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03,
          45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64]


def _wilder_rsi_reference(closes, n):
    """Straight transcription of Wilder's definition (= Pine ta.rsi)."""
    ch = np.diff(closes)
    gains, losses = np.clip(ch, 0, None), np.clip(-ch, 0, None)
    avg_g, avg_l = gains[:n].mean(), losses[:n].mean()
    out = {n: 100 - 100 / (1 + avg_g / avg_l)}
    for i in range(n, len(ch)):
        avg_g = (avg_g * (n - 1) + gains[i]) / n
        avg_l = (avg_l * (n - 1) + losses[i]) / n
        out[i + 1] = 100 - 100 / (1 + avg_g / avg_l)
    return out


def test_rsi_matches_wilder_definition():
    r = ta.rsi(pd.Series(CLOSES), 14)
    assert r.iloc[:14].isna().all()
    assert r.iloc[14] == pytest.approx(70.464, abs=0.001)
    for i, expected in _wilder_rsi_reference(CLOSES, 14).items():
        assert r.iloc[i] == pytest.approx(expected, abs=1e-9)


def test_ema_is_sma_seeded_like_pine():
    x = pd.Series(np.arange(1, 11, dtype=float))
    e = ta.ema(x, 3)
    assert e.iloc[:2].isna().all()
    assert e.iloc[2] == pytest.approx(2.0)           # SMA(1, 2, 3)
    assert e.iloc[3] == pytest.approx(0.5 * 4 + 0.5 * 2)


def test_rma_handles_leading_nan():
    x = pd.Series([np.nan, 1.0, 2.0, 3.0, 4.0])
    r = ta.rma(x, 2)
    assert np.isnan(r.iloc[1]) and r.iloc[2] == pytest.approx(1.5)


def test_crossover_and_crossunder():
    a = pd.Series([1, 2, 3, 2, 1], dtype=float)
    assert ta.crossover(a, 2.5).tolist() == [False, False, True, False, False]
    assert ta.crossunder(a, 1.5).tolist() == [False, False, False, False, True]


def test_supertrend_direction_is_valid(ohlcv):
    line, direction = ta.supertrend(ohlcv, 3.0, 10)
    valid = direction.dropna()
    assert set(valid.unique()) <= {-1.0, 1.0}
    up = direction == -1
    assert (line[up] <= ohlcv["close"][up] * 1.0001).all()   # uptrend line sits below price
