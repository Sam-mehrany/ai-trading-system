"""Push notifications to Telegram. Optional: without credentials in .env they are only logged.

Setup: talk to @BotFather to create a bot (gives TELEGRAM_BOT_TOKEN), send your bot one
message, then read your chat id from https://api.telegram.org/bot<token>/getUpdates
(TELEGRAM_CHAT_ID). `trading paper alert-test` checks the setup.

Sending never raises: a dead alert channel must not stop the trading loop.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from trading.live.runner import StepReport
    from trading.live.store import SessionInfo

log = logging.getLogger(__name__)


def enabled() -> bool:
    return bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"))


def send(text: str) -> bool:
    if not enabled():
        log.info("alert: %s", text)
        return False
    try:
        r = httpx.post(
            f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendMessage",
            json={"chat_id": os.environ["TELEGRAM_CHAT_ID"], "text": text[:4000], "disable_web_page_preview": True},
            timeout=15,
        )
        r.raise_for_status()
        return True
    except Exception as e:  # noqa: BLE001 - see module docstring
        log.warning("Telegram alert failed: %s", str(e).replace(os.environ["TELEGRAM_BOT_TOKEN"], "***"))
        return False


def messages(sess: SessionInfo, rep: StepReport) -> list[str]:
    """One message per event worth a notification: fills, kill switch, errors, ledger gaps."""
    tag = f"[{sess.name or f'session {sess.id}'} {sess.timeframe}]"
    out = []
    for f in rep.opened:
        o = f.order
        stop = f", stop {o.stop:.6g}" if o is not None and o.stop is not None else ""
        target = f", target {o.target:.6g}" if o is not None and o.target is not None else ""
        verb = "BUY" if f.side == "buy" else "SELL SHORT"
        out.append(f"{tag} {verb} {f.symbol} {f.qty:.6g} @ {f.price:.6g} ({o.strategy_key if o else '?'}){stop}{target}")
    for t in rep.closed:
        verb = "SELL" if t.side > 0 else "BUY TO COVER"
        out.append(f"{tag} {verb} {t.symbol} @ {t.exit_price:.6g} ({t.exit_reason}): "
                   f"{t.pnl:+.2f} ({t.net_ret * 100:+.2f}% after costs)")
    for kind, symbol, message, _, _ in rep.events:
        out.append(f"{tag} {kind.upper()}{' ' + symbol if symbol else ''}: {message}")
    if rep.problems:
        out.append(f"{tag} RECONCILIATION: " + "; ".join(rep.problems))
    if rep.status != "active" and (rep.closed or rep.events):
        out.append(f"{tag} session is now {rep.status}")
    return out
