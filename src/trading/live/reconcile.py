"""Reconciliation: does the session's state agree with its own fill ledger?

The paper broker is the system itself, so the "broker side" is the fills table: cash
and positions rebuilt from every fill must equal what the session holds. Any gap
means a bug in fills, sizing or storage. With a real exchange adapter the same check
runs against the exchange's balances. Phase 3 is done when sessions run for weeks
without a single finding here.

Margin accounts (live/models.py) book P&L in the account currency at the close, so their
balance is checked against the realised trades instead: budget + realised P&L - entry
fees of the positions still open. Positions are checked as signed quantities (a short is
negative), and every fee in the fill ledger must belong to a trade or an open position.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

from trading import db

CASH_TOL = Decimal("1e-6")      # relative to the budget
QTY_TOL = Decimal("1e-9")       # relative to the position


def check(session_id: int) -> list[str]:
    with db.pool().connection() as conn:
        budget, cash, account = conn.execute("SELECT budget, cash, account FROM sessions WHERE id = %s",
                                             (session_id,)).fetchone()
        fills = conn.execute(
            """SELECT o.symbol, o.side, f.qty, f.price, f.fee FROM fills f JOIN orders o ON o.id = f.order_id
               WHERE o.session_id = %s""", (session_id,)).fetchall()
        positions = conn.execute("SELECT symbol, side, qty, entry_fee FROM positions WHERE session_id = %s",
                                 (session_id,)).fetchall()
        mark = conn.execute("SELECT cash FROM session_equity WHERE session_id = %s ORDER BY ts DESC LIMIT 1",
                            (session_id,)).fetchone()
        if account == "margin":
            pnl, fees = conn.execute("SELECT coalesce(sum(pnl), 0), coalesce(sum(fees), 0) FROM session_trades "
                                     "WHERE session_id = %s", (session_id,)).fetchone()
    marked = mark[0] if mark else None
    if account == "margin":
        return compare_margin(budget, cash, fills, positions, pnl, fees, marked)
    return compare(budget, cash, fills, {sym: qty for sym, _, qty, _ in positions}, marked)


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


def compare_margin(budget: Decimal, cash: Decimal, fills: list[tuple], positions: list[tuple],
                   realised_pnl: Decimal, trade_fees: Decimal, marked_cash: Decimal | None = None) -> list[str]:
    """fills: (symbol, side, qty, price, fee); positions: (symbol, side, qty, entry_fee). Pure, testable."""
    signed: dict[str, Decimal] = defaultdict(Decimal)
    fill_fees = Decimal(0)
    for sym, side, qty, _, fee in fills:
        signed[sym] += qty if side == "buy" else -qty
        fill_fees += fee
    held = {sym: side * qty for sym, side, qty, _ in positions}
    open_fees = sum((Decimal(fee) for *_, fee in positions), Decimal(0))

    problems = []
    tol = CASH_TOL * max(Decimal(1), abs(Decimal(budget)))
    expected = Decimal(budget) + Decimal(realised_pnl) - open_fees
    if abs(expected - cash) > tol:
        problems.append(f"balance {cash:.6f} but trades imply {expected:.6f}")
    if marked_cash is not None and abs(Decimal(marked_cash) - cash) > tol:
        problems.append(f"balance {cash:.6f} but the last equity mark has {marked_cash:.6f}")
    if abs(fill_fees - Decimal(trade_fees) - open_fees) > tol:
        problems.append(f"fills charged {fill_fees:.6f} in fees but trades and positions account for "
                        f"{Decimal(trade_fees) + open_fees:.6f}")
    for sym in sorted(set(signed) | set(held)):
        want, have = signed.get(sym, Decimal(0)), Decimal(held.get(sym, 0))
        if abs(want - have) > QTY_TOL * max(Decimal(1), abs(want)):
            problems.append(f"{sym}: position {have} but fills imply {want}")
    return problems


def record(session_id: int, problems: list[str]) -> None:
    with db.pool().connection() as conn:
        conn.execute("INSERT INTO journal (session_id, kind, message, data) VALUES (%s, 'error', %s, %s)",
                     (session_id, "RECONCILIATION: " + "; ".join(problems)[:1000], None))
