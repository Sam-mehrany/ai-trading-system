"""In-memory state of a paper session. Loaded from and saved to the DB around each step.

Two account types:
  * spot (crypto): buying spends cash, selling returns it; long only; equity = cash + holdings.
  * margin (forex): `cash` is the balance; opening costs only the fee, closing books the
    P&L (converted to the account currency) plus financing; long and short; equity =
    balance + open P&L. Total open notional is capped by `max_leverage` x equity.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import pandas as pd

from trading import fx


@dataclass
class Position:
    symbol: str
    strategy_key: str
    qty: float
    entry_price: float          # actual fill incl. spread + slippage
    entry_ts: pd.Timestamp
    stop: float | None
    target: float | None
    entry_fee: float            # account currency
    signal_id: int | None = None
    side: int = 1               # +1 long, -1 short
    financing_rate: float = 0.0  # margin: current annual rate on the entry notional for this side (+ earned)
    order: Order | None = field(default=None, repr=False)   # entry order, if opened this step


@dataclass
class Order:
    symbol: str
    side: str                   # buy / sell (an entry buys a long and sells a short; its exit does the opposite)
    qty: float
    reason: str                 # entry / signal / kill / stop / target
    strategy_key: str
    bar_ts: pd.Timestamp        # close of this bar created the order; fills at the next open
    stop: float | None = None
    target: float | None = None
    signal_id: int | None = None
    signal_price: float | None = None
    client_order_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    decision: Decision | None = field(default=None, repr=False)   # the signal row that created it
    status: str = "pending"     # pending / filled / cancelled
    db_id: int | None = None

    @property
    def is_entry(self) -> bool:
        return self.reason == "entry"


@dataclass
class FillEvent:
    order: Order | None         # None for stop / target fills
    symbol: str
    side: str
    ts: pd.Timestamp
    qty: float
    price: float
    fee: float
    reason: str
    slippage_bps: float | None = None


@dataclass
class ClosedTrade:
    symbol: str
    strategy_key: str
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    qty: float
    entry_price: float
    exit_price: float
    fees: float                 # account currency, both sides
    pnl: float                  # account currency, after fees and financing
    net_ret: float
    exit_reason: str
    side: int = 1
    financing: float = 0.0      # margin accounts: earned (+) or paid (-) while holding
    fx_rate: float = 1.0        # account-currency value of one quote unit the P&L was converted at
    financing_rate: float = 0.0  # annual rate the financing was computed with


@dataclass
class Decision:
    """Every candidate is recorded, taken or not: rejected signals are evidence too."""
    symbol: str
    strategy_key: str
    bar_ts: pd.Timestamp
    entry: float
    stop: float | None
    target: float | None
    regime: str | None
    expected_edge_bps: float | None
    est_cost_bps: float | None
    net_edge_bps: float | None
    decision: str               # taken / rejected_cost / rejected_risk / rejected_limit / vetoed / no_evidence
    reason: str
    qty: float | None = None
    llm_verdict: dict | None = None
    signal_id: int | None = None
    shadow: dict | None = None     # what the LLM shadow selector said about this candidate (never traded on)
    side: int = 1


@dataclass
class SessionState:
    session_id: int
    cash: float
    equity_peak: float
    status: str                                     # active / stopped / killed
    last_bar_ts: pd.Timestamp | None
    positions: dict[str, Position] = field(default_factory=dict)
    pending: list[Order] = field(default_factory=list)
    # produced during a step, persisted afterwards
    touched: list[Order] = field(default_factory=list)    # every order created or changed this step
    fills: list[FillEvent] = field(default_factory=list)
    closed: list[ClosedTrade] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    journal: list[tuple[str, str | None, str, dict | None, pd.Timestamp | None]] = field(default_factory=list)
    equity_marks: list[tuple[pd.Timestamp, float, float, float, int]] = field(default_factory=list)
    clock: pd.Timestamp | None = None                     # bar being processed, stamps journal entries
    account: str = "spot"                                 # spot / margin (module docstring)
    account_ccy: str | None = None                        # margin: P&L is booked in this currency

    def reset_step(self) -> None:
        """Forget what a save has persisted. The last equity mark stays: the day roll reads it."""
        self.touched, self.fills, self.closed, self.decisions, self.journal = [], [], [], [], []
        self.equity_marks = self.equity_marks[-1:]
        for p in self.positions.values():
            p.order = None

    def add_order(self, o: Order) -> None:
        self.pending.append(o)
        self.touched.append(o)

    def set_status(self, o: Order, status: str) -> None:
        o.status = status
        if o not in self.touched:
            self.touched.append(o)

    def note(self, kind: str, message: str, symbol: str | None = None, data: dict | None = None) -> None:
        self.journal.append((kind, symbol, message, data, self.clock))

    @property
    def margin(self) -> bool:
        return self.account == "margin"

    def conv(self, symbol: str, price: float) -> float:
        """Account-currency value of one unit of the symbol's quote currency (1 for spot)."""
        return fx.quote_to_account(symbol, price, self.account_ccy) if self.margin else 1.0

    def notional(self, p: Position, price: float) -> float:
        """Size of a position at `price`, in the account currency."""
        if not self.margin:
            return p.qty * price
        return p.qty * price * self.conv(p.symbol, price)

    def value(self, p: Position, price: float) -> float:
        """What a position adds to equity: spot, its market value; margin, its open P&L incl. financing so far."""
        if not self.margin:
            return p.qty * price
        return (p.side * p.qty * (price - p.entry_price) + self.accrued_quote(p)) * self.conv(p.symbol, price)

    def accrued_quote(self, p: Position) -> float:
        """Financing a margin position has accrued up to the bar being processed, in its quote currency.

        Brokers book swaps every night; booking them only at the exit would let months of carry
        land on one day, after the kill switch and the daily loss limit had looked at inflated equity.
        The rate is the instrument's current one for the whole holding period, as in the backtest.
        """
        if not p.financing_rate or self.clock is None:
            return 0.0
        days = (self.clock - p.entry_ts).total_seconds() / 86400
        return p.qty * p.entry_price * p.financing_rate * days / 365

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(self.value(p, prices.get(s, p.entry_price)) for s, p in self.positions.items())
