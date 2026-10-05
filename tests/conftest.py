import os

import numpy as np
import pandas as pd
import pytest
import yaml

from trading.config import ROOT, get_settings


@pytest.fixture(scope="session", autouse=True)
def settings_with_a_forex_market(tmp_path_factory):
    """Tests use config/settings.yaml, which may be an older copy with only the crypto market
    (that still works for the app). Give the tests one that also has the forex market."""
    path = ROOT / "config" / "settings.yaml"
    raw = (yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}) or {}
    markets = raw.get("markets") or {"crypto": raw.pop("market", None) or {}}
    if "forex" in markets:
        yield
        return
    raw.pop("market", None)
    raw["markets"] = {**markets, "forex": {"asset_class": "forex", "exchange": "mt5", "quote": "USD",
                                           "account": "margin", "watchlist": ["EUR/USD", "USD/JPY"]}}
    raw.setdefault("active_market", "crypto")
    test_settings = tmp_path_factory.mktemp("settings") / "settings.yaml"
    test_settings.write_text(yaml.safe_dump(raw), encoding="utf-8")
    old = os.environ.get("TRADING_SETTINGS")
    os.environ["TRADING_SETTINGS"] = str(test_settings)
    get_settings.cache_clear()
    yield
    if old is None:
        os.environ.pop("TRADING_SETTINGS", None)
    else:
        os.environ["TRADING_SETTINGS"] = old
    get_settings.cache_clear()


def make_ohlcv(n: int = 1500, seed: int = 7, drift: float = 0.0002, vol: float = 0.01) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, vol / 4, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, vol / 2, n)))
    idx = pd.date_range("2023-01-01", periods=n, freq="4h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.uniform(1e3, 5e3, n)}, index=idx)


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()
