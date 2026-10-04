"""In-memory state of a paper session. Loaded from and saved to the DB around each step."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Position:
    symbol: str
    strategy_key: str
    qty: float
    entry_price: float          # actual fill incl. spread + slippage
    entry_ts: pd.Timestamp
    stop: float | None
    target: float | None
    entry_fee: float
    signal_id: int | None = None
    order: Order | None = field(default=None, repr=False)   # entry order, if opened this step


@dataclass
class Order:
    symbol: str
    side: str                   # buy / sell
    qty: float
    reason: str                 # entry / signal / kill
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
    fees: float
    pnl: float
    net_ret: float
    exit_reason: str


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

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(p.qty * prices.get(s, p.entry_price) for s, p in self.positions.items())
