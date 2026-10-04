"""Settings loaded from config/settings.yaml plus secrets from .env."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]


class MarketSettings(BaseModel):
    asset_class: str = "crypto"
    exchange: str = "binance"
    quote: str = "USDT"
    watchlist_size: int = 20
    watchlist: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)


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
    market: MarketSettings = Field(default_factory=MarketSettings)
    data: DataSettings = Field(default_factory=DataSettings)
    backtest: BacktestSettings = Field(default_factory=BacktestSettings)
    validation: ValidationSettings = Field(default_factory=ValidationSettings)
    harvest: HarvestSettings = Field(default_factory=HarvestSettings)
    paper: PaperSettings = Field(default_factory=PaperSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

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
    path = path or ROOT / "config" / "settings.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    return Settings.model_validate(raw or {})
