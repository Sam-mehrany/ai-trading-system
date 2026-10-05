"""Reconciliation: does the session's state agree with its own fill ledger?

The paper broker is the system itself, so the "broker side" is the fills table: cash
and positions rebuilt from every fill must equal what the session holds. Any gap
means a bug in fills, sizing or storage. With a real exchange adapter the same check
runs against the exchange's balances. Phase 3 is done when sessions run for weeks
without a single finding here.

Margin accounts (live/models.py) book P&L in the account currency at the close. There every
closed trade is recomputed from its two fills: side x qty x price move x conversion rate -
fees + financing. The conversion rate is recomputed from the exit's mid price (the exit
fill's price and recorded slippage give it back) with the rule of the account currency,
and the financing from its rate and the time held. The balance must equal budget + those
P&Ls - entry fees of the positions still open. Positions are checked as signed quantities
(a short is negative), and every fee in the ledger must belong to a trade or an open position.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

from trading import db

CASH_TOL = Decimal("1e-6")      # relative to the budget
QTY_TOL = Decimal("1e-9")       # relative to the position


def check(session_id: int) -> list[str]:
    with db.pool().connection() as conn:
        budget, cash, account, ccy = conn.execute(
            "SELECT budget, cash, account, account_ccy FROM sessions WHERE id = %s", (session_id,)).fetchone()
        fills = conn.execute(
            """SELECT o.symbol, o.side, f.qty, f.price, f.fee, f.ts, f.slippage_bps
               FROM fills f JOIN orders o ON o.id = f.order_id
               WHERE o.session_id = %s ORDER BY f.ts, f.id""", (session_id,)).fetchall()
        positions = conn.execute("SELECT symbol, side, qty, entry_fee FROM positions WHERE session_id = %s",
                                 (session_id,)).fetchall()
        mark = conn.execute("SELECT cash FROM session_equity WHERE session_id = %s ORDER BY ts DESC LIMIT 1",
                            (session_id,)).fetchone()
        trades = conn.execute(
            """SELECT symbol, side, qty, entry_ts, exit_ts, entry_price, exit_price, fees, financing, pnl, fx_rate,
                      financing_rate
               FROM session_trades WHERE session_id = %s ORDER BY exit_ts, id""", (session_id,)).fetchall()
    marked = mark[0] if mark else None
    if account == "margin":
        return compare_margin(budget, cash, fills, positions, trades, marked, ccy)
    return compare(budget, cash, [f[:5] for f in fills], {sym: qty for sym, _, qty, _ in positions}, marked)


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


def account_rate(symbol: str, mid: Decimal, account_ccy: str) -> Decimal | None:
    """Account-currency value of one quote unit, by its own rule (independent of the broker's fx helper)."""
    base, _, quote = symbol.partition("/")
    if quote == account_ccy:
        return Decimal(1)
    if base == account_ccy:
        return 1 / mid
    return None


def compare_margin(budget: Decimal, cash: Decimal, fills: list[tuple], positions: list[tuple],
                   trades: list[tuple], marked_cash: Decimal | None = None, account_ccy: str | None = None,
                   ) -> list[str]:
    """Pure, testable.

    fills: (symbol, side, qty, price, fee, ts, slippage_bps); positions: (symbol, side, qty, entry_fee);
    trades: (symbol, side, qty, entry_ts, exit_ts, entry_price, exit_price, fees, financing, pnl, fx_rate,
    financing_rate).
    """
    signed: dict[str, Decimal] = defaultdict(Decimal)
    fill_fees = Decimal(0)
    at: dict[tuple, list[tuple[Decimal, Decimal | None]]] = defaultdict(list)
    for sym, side, qty, price, fee, ts, slip in fills:
        signed[sym] += qty if side == "buy" else -qty
        fill_fees += fee
        at[(sym, side, ts)].append((price, slip))
    held = {sym: side * qty for sym, side, qty, _ in positions}
    open_fees = sum((Decimal(fee) for *_, fee in positions), Decimal(0))

    problems = []
    tol = CASH_TOL * max(Decimal(1), abs(Decimal(budget)))
    realised = trade_fees = Decimal(0)
    for sym, side, qty, entry_ts, exit_ts, entry_px, exit_px, fees, financing, pnl, rate, fin_rate in trades:
        realised += pnl
        trade_fees += fees
        name = f"{sym} trade {entry_ts:%Y-%m-%d %H:%M}"
        entry_fill = [p for p, _ in at.get((sym, "buy" if side > 0 else "sell", entry_ts), []) if p == entry_px]
        exit_fill = [(p, slip) for p, slip in at.get((sym, "sell" if side > 0 else "buy", exit_ts), [])
                     if p == exit_px]
        if not entry_fill or not exit_fill:
            problems.append(f"{name}: prices {entry_px} -> {exit_px} have no matching fills")
            continue
        expected = side * qty * (exit_px - entry_px) * rate - fees + financing
        if abs(expected - pnl) > tol:
            problems.append(f"{name}: P&L {pnl:.6f} but its fills imply {expected:.6f}")
        # from instants: the database may hand back local times, and a DST change is not an hour held
        days = Decimal(repr((exit_ts.timestamp() - entry_ts.timestamp()) / 86400))
        want_fin = qty * entry_px * fin_rate * days / 365 * rate
        if abs(want_fin - financing) > tol:
            problems.append(f"{name}: financing {financing:.6f} but {fin_rate} a year over {days:.4f} days "
                            f"is {want_fin:.6f}")
        if account_ccy:
            slip = exit_fill[0][1]
            mid = exit_px / (1 - side * slip / Decimal(10_000)) if slip is not None else exit_px
            want = account_rate(sym, mid, account_ccy)
            if want is None or abs(Decimal(rate) / want - 1) > Decimal("1e-9"):
                problems.append(f"{name}: converted at {rate}, the exit mid {mid:.8g} implies {want}")

    expected_cash = Decimal(budget) + realised - open_fees
    if abs(expected_cash - cash) > tol:
        problems.append(f"balance {cash:.6f} but trades imply {expected_cash:.6f}")
    if marked_cash is not None and abs(Decimal(marked_cash) - cash) > tol:
        problems.append(f"balance {cash:.6f} but the last equity mark has {marked_cash:.6f}")
    if abs(fill_fees - trade_fees - open_fees) > tol:
        problems.append(f"fills charged {fill_fees:.6f} in fees but trades and positions account for "
                        f"{trade_fees + open_fees:.6f}")
    for sym in sorted(set(signed) | set(held)):
        want, have = signed.get(sym, Decimal(0)), Decimal(held.get(sym, 0))
        if abs(want - have) > QTY_TOL * max(Decimal(1), abs(want)):
            problems.append(f"{sym}: position {have} but fills imply {want}")
    return problems


def record(session_id: int, problems: list[str]) -> None:
    with db.pool().connection() as conn:
        conn.execute("INSERT INTO journal (session_id, kind, message, data) VALUES (%s, 'error', %s, %s)",
                     (session_id, "RECONCILIATION: " + "; ".join(problems)[:1000], None))
