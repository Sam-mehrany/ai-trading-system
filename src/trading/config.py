"""Settings loaded from config/settings.yaml plus secrets from .env."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]


class OandaSettings(BaseModel):
    environment: str = "practice"      # practice / live; OANDA_API_TOKEN and OANDA_ACCOUNT_ID live in .env


class MT5Settings(BaseModel):
    terminal_path: str | None = None   # terminal64.exe; None: the installed / running terminal
    server_time: str = "NY+7"          # broker clock: NY+7 (US DST), EET (EU DST), UTC, or fixed like UTC+2
    symbol_suffix: str = ""            # some brokers name pairs EURUSD.m or EURUSDpro
    # MT5_LOGIN / MT5_PASSWORD / MT5_SERVER in .env are optional: a terminal already logged in is used as is


class MarketSettings(BaseModel):
    asset_class: str = "crypto"        # crypto / forex
    exchange: str = "binance"          # data source: a ccxt exchange id, or "mt5" / "oanda" (forex)
    quote: str = "USDT"                # crypto: quote currency of the watchlist; forex: account currency
    watchlist_size: int = 20
    watchlist: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    account: str = "spot"              # spot: buys with cash, long only; margin: long and short, with leverage
    fee: float | None = None           # commission per side as a fraction of notional; None: the exchange's fee
    costs: dict = Field(default_factory=dict)   # overrides of the `backtest` cost settings for this market
    paper: dict = Field(default_factory=dict)   # overrides of the `paper` defaults for this market's sessions
    oanda: OandaSettings = Field(default_factory=OandaSettings)
    mt5: MT5Settings = Field(default_factory=MT5Settings)

    @property
    def allow_short(self) -> bool:
        return self.account == "margin"


class DataSettings(BaseModel):
    timeframes: list[str] = Field(default_factory=lambda: ["1h", "4h", "1d"])
    backfill_days: int = 365
    poll_seconds: int = 60


class BacktestSettings(BaseModel):
    capital: float = 10_000
    default_fee: float = 0.001
    default_spread: float = 0.0005
    slip_base: float = 0.0001
    impact_k: float = 1.0


class Criteria(BaseModel):
    min_oos_trades: int = 100
    min_profit_factor: float = 1.3
    max_drawdown: float = 0.25
    max_cost_share: float = 0.4
    min_positive_windows: float = 0.6
    min_deflated_sharpe: float = 0.95
    holdout_positive: bool = True


class ValidationSettings(BaseModel):
    holdout_frac: float = 0.25
    initial_train_frac: float = 0.4
    n_windows: int = 5
    min_train_trades: int = 20
    min_bars: int = 500
    criteria: Criteria = Field(default_factory=Criteria)


class PaperSettings(BaseModel):
    risk_per_trade: float = 0.01
    max_position_frac: float = 0.25
    max_open_positions: int = 5
    max_daily_loss: float = 0.03
    kill_drawdown: float = 0.15
    max_trades_per_day: int = 10
    default_stop_atr: float = 2.5
    cost_margin: float = 1.5
    edge_shrink_trades: int = 30
    max_correlation: float = 0.9
    llm_veto: bool = True
    llm_fail_open: bool = True
    llm_shadow: bool = True            # the LLM also picks among all candidates; recorded only, never traded
    max_leverage: float = 1.0          # margin accounts: total open notional <= equity x this
    lookback_bars: int = 2000          # history loaded per run: indicator warm-up for the live signals


class HarvestSettings(BaseModel):
    min_interval_seconds: float = 8
    cache_dir: str = "data_cache/tradingview"
    fetch_source: bool = True


class LLMSettings(BaseModel):
    base_url: str = "http://localhost:11434"
    model: str = "gemma3:12b"
    coder_model: str = "qwen2.5-coder:14b"
    temperature: float = 0
    max_tokens: int = 1024
    num_ctx: int = 12288
    timeout_seconds: int = 180


class LoggingSettings(BaseModel):
    level: str = "INFO"
    file: str = "logs/trading.log"


class Settings(BaseModel):
    active_market: str = "crypto"      # which market commands work on; `trading --market forex ...` overrides
    markets: dict[str, MarketSettings] = Field(default_factory=lambda: {"crypto": MarketSettings()})
    data: DataSettings = Field(default_factory=DataSettings)
    backtest: BacktestSettings = Field(default_factory=BacktestSettings)
    validation: ValidationSettings = Field(default_factory=ValidationSettings)
    harvest: HarvestSettings = Field(default_factory=HarvestSettings)
    paper: PaperSettings = Field(default_factory=PaperSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    @model_validator(mode="before")
    @classmethod
    def _legacy_single_market(cls, data):
        """Before forex there was one `market:` block; it becomes the market named crypto."""
        if isinstance(data, dict) and isinstance(data.get("market"), dict):
            if "markets" in data:
                raise ValueError("it has both the old `market:` block and the new `markets:` block (a merge of "
                                 "an edited old file?): move your edits into markets.crypto and delete `market:`")
            data = dict(data)
            data["markets"] = {"crypto": data.pop("market")}
        return data

    @model_validator(mode="after")
    def _known_active_market(self):
        if self.active_market not in self.markets:
            raise ValueError(f"active market {self.active_market!r} is not one of {sorted(self.markets)}")
        for name, m in self.markets.items():
            for block, model in (("costs", BacktestSettings), ("paper", PaperSettings)):
                unknown = sorted(set(getattr(m, block)) - set(model.model_fields))
                if unknown:
                    raise ValueError(f"markets.{name}.{block}: unknown setting(s) {unknown}")
            self.costs_for(m)          # type errors in the overrides surface here, not mid-run
            self.paper_for(m)
        return self

    @property
    def market(self) -> MarketSettings:
        return self.markets[self.active_market]

    def market_for_exchange(self, exchange: str) -> MarketSettings:
        """The market whose data source is `exchange` (sessions and candles store the exchange id)."""
        for m in self.markets.values():
            if m.exchange == exchange:
                return m
        raise KeyError(f"no market in settings uses exchange {exchange!r}")

    def costs_for(self, market: MarketSettings) -> BacktestSettings:
        return BacktestSettings.model_validate({**self.backtest.model_dump(), **market.costs})

    def paper_for(self, market: MarketSettings) -> PaperSettings:
        return PaperSettings.model_validate({**self.paper.model_dump(), **market.paper})

    @property
    def database_url(self) -> str:
        user = os.getenv("POSTGRES_USER", "trader")
        password = os.getenv("POSTGRES_PASSWORD", "trader_dev")
        host = os.getenv("POSTGRES_HOST", "localhost")
        port = os.getenv("POSTGRES_PORT", "5433")
        db = os.getenv("POSTGRES_DB", "trading")
        return f"postgresql://{user}:{password}@{host}:{port}/{db}"


@lru_cache
def get_settings(path: Path | None = None) -> Settings:
    load_dotenv(ROOT / ".env")
    path = path or Path(os.getenv("TRADING_SETTINGS") or ROOT / "config" / "settings.yaml")
    try:
        raw = (yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}) or {}
    except yaml.YAMLError as e:              # e.g. merge conflict markers left after a `git pull`
        raise ValueError(f"{path} is not valid YAML: {e}") from None
    if os.getenv("TRADING_MARKET"):                      # set by `trading --market ...`
        raw = {**raw, "active_market": os.environ["TRADING_MARKET"]}
    return Settings.model_validate(raw)
