"""Translate a stored Pine strategy into a checked Python port.

Loop: prompt the coder model -> extract code -> run checks in a subprocess ->
on failure feed the errors back -> up to `max_attempts`. Every attempt's code
and report is kept in the final port row's test_report for review.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from psycopg.types.json import Jsonb
from psycopg.rows import dict_row

from trading import db
from trading.backtest.store import clean
from trading.config import get_settings
from trading.llm.client import LLMClient, LLMError
from trading.translate.prompt import SYSTEM, build_prompt, repair_prompt

log = logging.getLogger(__name__)
CHECK_TIMEOUT = 180


@dataclass
class TranslationResult:
    strategy_id: int
    port_id: int | None
    passed: bool
    attempts: int
    report: dict


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip() if "class " in text and "Strategy" in text else None


def check_code(code: str, candles_csv: Path, key: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "trading.translate.check_worker", path, str(candles_csv), key],
            capture_output=True, text=True, timeout=CHECK_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "errors": [f"timed out after {CHECK_TIMEOUT}s (infinite loop or very slow code)"],
                "warnings": [], "stats": {}}
    finally:
        Path(path).unlink(missing_ok=True)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return {"ok": False, "errors": [f"checker produced no report: {proc.stderr[-500:]}"],
                "warnings": [], "stats": {}}


def check_data(symbol: str = "BTC/USDT", timeframe: str = "4h") -> Path:
    """Real candles the checks run on, exported once per session."""
    s = get_settings()
    path = Path(tempfile.gettempdir()) / f"trading_check_{symbol.replace('/', '')}_{timeframe}.csv"
    if not path.exists():
        df = db.load_candles(s.market.exchange, symbol, timeframe)
        if df.empty:
            raise RuntimeError(f"No candles for {symbol} {timeframe}; run `trading backfill` first")
        df.to_csv(path)
    return path


def load_strategy_row(strategy_id: int) -> dict:
    with db.pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM strategies WHERE id = %s", (strategy_id,))
        row = cur.fetchone()
    if not row:
        raise KeyError(f"strategy {strategy_id} not found")
    return row


def translate(strategy_id: int, max_attempts: int = 4, model: str | None = None) -> TranslationResult:
    row = load_strategy_row(strategy_id)
    if not row["pine_source"]:
        raise ValueError(f"strategy {strategy_id} has no source code (protected or not fetched)")
    key = row["key"] or f"tv_{strategy_id}"
    sa = row["static_analysis"] or {}
    note = "; ".join(filter(None, [
        sa.get("long_only_port_note"),
        f"repaint risk {sa.get('repaint_risk')}: {'; '.join(sa.get('repaint_reasons', []))}"
        if sa.get("repaint_risk") not in (None, "low") else None,
        f"declaration: {sa.get('declaration')}" if sa.get("declaration") else None,
    ]))

    llm = LLMClient(model=model or get_settings().llm.coder_model)
    candles = check_data()
    user = build_prompt(key, row["title"], row["pine_source"], note)
    history: list[dict] = []
    attempts: list[dict] = []
    code, report = None, {"ok": False, "errors": ["no attempt made"]}

    for attempt in range(1, max_attempts + 1):
        try:
            # ~3 characters per token for code; room for a 4k-token reply; 2k granularity
            chars = len(SYSTEM) + len(user) + sum(len(m["content"]) for m in history)
            ctx = min(32768, (chars // 3 + 4096 + 2047) // 2048 * 2048)
            reply = llm.chat(SYSTEM, user, history=history, max_tokens=4096, num_ctx=ctx)
        except LLMError as e:
            report = {"ok": False, "errors": [str(e)], "warnings": [], "stats": {}}
            break
        new_code = extract_code(reply)
        if not new_code:
            report = {"ok": False, "errors": ["reply contained no python code block"], "warnings": [], "stats": {}}
        else:
            code = new_code
            report = check_code(code, candles, key)
        attempts.append({"attempt": attempt, "errors": report.get("errors", []), "stats": report.get("stats", {})})
        log.info("translate %s attempt %d: %s", key, attempt, "ok" if report["ok"] else report["errors"][:2])
        if report["ok"]:
            break
        history += [{"role": "assistant", "content": reply},
                    {"role": "user", "content": repair_prompt(report["errors"])}]

    port_id = None
    if code:
        port_id = save_port(strategy_id, code, llm.model, report, attempts)
    return TranslationResult(strategy_id, port_id, bool(report.get("ok")), len(attempts), report)


def save_port(strategy_id: int, code: str, model: str, report: dict, attempts: list[dict]) -> int:
    from trading.strategies.ports import load_strategy_class

    params_schema = None
    try:
        cls = load_strategy_class(code, "tmp")
        params_schema = {"defaults": cls.defaults, "grid": cls.grid}
    except Exception:
        pass
    with db.pool().connection() as conn, conn.transaction():
        version = conn.execute(
            "SELECT coalesce(max(version), 0) + 1 FROM strategy_ports WHERE strategy_id = %s", (strategy_id,)
        ).fetchone()[0]
        return conn.execute(
            """INSERT INTO strategy_ports (strategy_id, version, python_code, params_schema, translation_model,
                   test_status, code_hash, test_report)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (strategy_id, version, code, Jsonb(clean(params_schema)) if params_schema else None, model,
             "passed" if report.get("ok") else "failed", hashlib.sha1(code.encode()).hexdigest(),
             Jsonb(clean({**report, "attempts": attempts}))),
        ).fetchone()[0]
