"""Logging to console (rich) and a rotating file."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from rich.logging import RichHandler

from trading.config import ROOT, get_settings

_configured = False


def setup_logging() -> None:
    global _configured
    if _configured:
        return
    cfg = get_settings().logging
    log_path = ROOT / cfg.file
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = RotatingFileHandler(log_path, maxBytes=10_000_000, backupCount=5, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))

    logging.basicConfig(
        level=cfg.level,
        format="%(message)s",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False), file_handler],
    )
    # ccxt/httpx are chatty at INFO
    logging.getLogger("httpx").setLevel(logging.WARNING)
    _configured = True
