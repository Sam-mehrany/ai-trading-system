"""Reconciliation: does the session's state agree with its own fill ledger?

The paper broker is the system itself, so the "broker side" is the fills table: cash
and positions rebuilt from every fill must equal what the session holds. Any gap
means a bug in fills, sizing or storage. With a real exchange adapter the same check
runs against the exchange's balances. Phase 3 is done when sessions run for weeks
without a single finding here.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

from trading import db

CASH_TOL = Decimal("1e-6")      # relative to the budget
QTY_TOL = Decimal("1e-9")       # relative to the position


def check(session_id: int) -> list[str]:
    with db.pool().connection() as conn:
        budget, cash = conn.execute("SELECT budget, cash FROM sessions WHERE id = %s", (session_id,)).fetchone()
        fills = conn.execute(
            """SELECT o.symbol, o.side, f.qty, f.price, f.fee FROM fills f JOIN orders o ON o.id = f.order_id
               WHERE o.session_id = %s""", (session_id,)).fetchall()
        held = dict(conn.execute("SELECT symbol, qty FROM positions WHERE session_id = %s", (session_id,)).fetchall())
        mark = conn.execute("SELECT cash FROM session_equity WHERE session_id = %s ORDER BY ts DESC LIMIT 1",
                            (session_id,)).fetchone()
    return compare(budget, cash, fills, held, mark[0] if mark else None)


def compare(budget: Decimal, cash: Decimal, fills: list[tuple], held: dict[str, Decimal],
            marked_cash: Decimal | None = None) -> list[str]:
    """fills: (symbol, side, qty, price, fee). Pure function, so it can be tested without a DB."""
    ledger_cash = Decimal(budget)
    ledger_qty: dict[str, Decimal] = defaultdict(Decimal)
    for sym, side, qty, price, fee in fills:
        if side == "buy":
            ledger_cash -= qty * price + fee
            ledger_qty[sym] += qty
        else:
            ledger_cash += qty * price - fee
            ledger_qty[sym] -= qty

    problems = []
    tol = CASH_TOL * max(Decimal(1), abs(Decimal(budget)))
    if abs(ledger_cash - cash) > tol:
        problems.append(f"cash {cash:.6f} but fills imply {ledger_cash:.6f}")
    if marked_cash is not None and abs(Decimal(marked_cash) - cash) > tol:
        problems.append(f"cash {cash:.6f} but the last equity mark has {marked_cash:.6f}")
    if ledger_cash < -tol:
        problems.append(f"negative cash {ledger_cash:.6f}")
    for sym in sorted(set(ledger_qty) | set(held)):
        want, have = ledger_qty.get(sym, Decimal(0)), Decimal(held.get(sym, 0))
        if abs(want - have) > QTY_TOL * max(Decimal(1), abs(want)):
            problems.append(f"{sym}: position {have} but fills imply {want}")
        if want < -QTY_TOL:
            problems.append(f"{sym}: sold more than bought ({want})")
    return problems


def record(session_id: int, problems: list[str]) -> None:
    with db.pool().connection() as conn:
        conn.execute("INSERT INTO journal (session_id, kind, message, data) VALUES (%s, 'error', %s, %s)",
                     (session_id, "RECONCILIATION: " + "; ".join(problems)[:1000], None))
