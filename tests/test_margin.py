"""Margin accounts in the paper core (forex): currency conversion, long and short accounting,
sizing within the leverage cap, the short side of a strategy, reconciliation and alerts. No DB."""

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from trading import fx
from trading.backtest.costs import CostModel
from trading.config import PaperSettings
from trading.live import alerts, reconcile
from trading.live.broker import Bar, PaperBroker
from trading.live.core import DayState, SessionCore, StrategyRun
from trading.live.decide import Candidate, Evidence, correlated, plan_entries
from trading.live.models import ClosedTrade, FillEvent, Order, Position, SessionState
from trading.live.runner import StepReport
from trading.live.store import dec
from trading.strategies.base import Strategy

D = Decimal
T0 = pd.Timestamp("2026-01-05", tz="UTC")       # a Monday
GOOD_EVIDENCE = Evidence(avg_gross_bps=500, n_trades=200, passed=True)
# adverse = half_spread + slip_base = 1.5 bps per fill (impact 0); fee 1 bp; longs pay 2 %/yr, shorts earn 1 %/yr
COST = CostModel(fee=0.0001, half_spread=0.0001, slip_base=0.00005, impact_k=0.0,
                 financing_long=-0.02, financing_short=0.01)
ADV = 0.00015


def margin_state(cash: float = 10_000.0) -> SessionState:
    return SessionState(1, cash, cash, "active", None, account="margin", account_ccy="USD")


def bar(ts, o, h, l, c) -> Bar:
    return Bar(ts, o, h, l, c, 0.001, 1e9)


def entry(sym, side, qty, signal_price, stop=None, target=None, ts=T0) -> Order:
    return Order(sym, side, qty, "entry", "k", ts - pd.Timedelta("4h"), stop=stop, target=target,
                 signal_price=signal_price)


def broker(*syms) -> PaperBroker:
    return PaperBroker({s: COST for s in syms})


# ---------------------------------------------------------------------------------------------- fx


def test_fx_split_and_supported():
    assert fx.split("EUR/USD") == ("EUR", "USD")
    assert fx.split("XAU/USD") == ("XAU", "USD")
    with pytest.raises(ValueError):
        fx.split("EURUSD")
    with pytest.raises(ValueError):
        fx.split("/USD")
    assert fx.supported("EUR/USD", "USD") and fx.supported("USD/JPY", "USD") and fx.supported("XAU/USD", "USD")
    assert not fx.supported("EUR/GBP", "USD")


def test_fx_quote_to_account():
    assert fx.quote_to_account("EUR/USD", 1.1, "USD") == 1.0          # quote is the account currency
    assert fx.quote_to_account("XAU/USD", 2400.0, "USD") == 1.0
    assert fx.quote_to_account("USD/JPY", 150.0, "USD") == 1 / 150    # 1 JPY = 1/150 USD
    with pytest.raises(ValueError, match="crosses"):
        fx.quote_to_account("EUR/GBP", 0.85, "USD")


# ----------------------------------------------------------------------------- SessionState values


def test_margin_state_conv_notional_value_equity():
    st = margin_state()
    eur = Position("EUR/USD", "k", 10_000, 1.1000, T0, None, None, 1.1)
    jpy = Position("USD/JPY", "k", 1_000, 150.0, T0, None, None, 0.1, side=-1)
    st.positions = {"EUR/USD": eur, "USD/JPY": jpy}

    assert st.margin
    assert st.conv("EUR/USD", 1.105) == 1.0
    assert st.conv("USD/JPY", 148.5) == 1 / 148.5
    with pytest.raises(ValueError):
        st.conv("EUR/GBP", 0.85)

    assert st.notional(eur, 1.105) == pytest.approx(11_050, rel=1e-12)
    assert st.notional(jpy, 148.5) == pytest.approx(1_000, rel=1e-12)        # USD base: 1000 USD
    assert st.value(eur, 1.105) == pytest.approx(50, rel=1e-9)               # +50 pips x 10k
    # short 1000 USD/JPY from 150 to 148.5: earns 1500 JPY = 1500 / 148.5 USD
    assert st.value(jpy, 148.5) == pytest.approx(1_500 / 148.5, rel=1e-12)
    assert st.value(jpy, 151.0) == pytest.approx(-1_000 / 151.0, rel=1e-12)  # a short loses when price rises
    assert st.equity({"EUR/USD": 1.105, "USD/JPY": 148.5}) == pytest.approx(10_000 + 50 + 1_500 / 148.5, rel=1e-12)
    assert st.equity({}) == 10_000                                           # unpriced: marked at entry, no P&L


def test_spot_state_unchanged():
    st = SessionState(1, 1_000.0, 1_000.0, "active", None)
    p = Position("BTC/USDT", "k", 0.5, 100.0, T0, None, None, 0.05)
    st.positions["BTC/USDT"] = p
    assert not st.margin
    assert st.conv("BTC/USDT", 120.0) == 1.0 and st.conv("EUR/GBP", 0.85) == 1.0   # no conversion in spot
    assert st.notional(p, 120.0) == 60.0
    assert st.value(p, 120.0) == 60.0                                         # market value, not P&L
    assert st.equity({"BTC/USDT": 120.0}) == 1_060.0
    assert st.equity({}) == 1_050.0


# ------------------------------------------------------------------------------- broker, margin


def test_margin_long_open_and_close_exact():
    st, b = margin_state(), broker("EUR/USD")
    o = entry("EUR/USD", "buy", 10_000, 1.1000, stop=1.09, target=1.12)
    st.add_order(o)
    b.process_bar(st, "EUR/USD", bar(T0, 1.1000, 1.1010, 1.0990, 1.1005))

    (f,) = st.fills
    assert o.status == "filled" and f.side == "buy" and f.reason == "entry"
    assert f.price == pytest.approx(1.100165, rel=1e-12)                      # 1.1 x (1 + 1.5 bps)
    assert f.fee == pytest.approx(1.100165, rel=1e-12)                        # 10k x 1.100165 x 1 bp, in USD
    assert f.slippage_bps == pytest.approx(1.5, rel=1e-9)
    assert st.cash == pytest.approx(10_000 - 1.100165, rel=1e-14)             # only the fee leaves the balance
    pos = st.positions["EUR/USD"]
    assert pos.side == 1 and pos.qty == 10_000 and pos.entry_fee == pytest.approx(1.100165, rel=1e-12)
    assert pos.stop == 1.09 and pos.target == 1.12
    assert st.equity({"EUR/USD": 1.1005}) == pytest.approx(10_000 - 1.100165 + 10_000 * (1.1005 - 1.100165))

    t1 = T0 + pd.Timedelta(days=2)
    st.add_order(Order("EUR/USD", "sell", 10_000, "signal", "k", t1 - pd.Timedelta("4h")))
    b.process_bar(st, "EUR/USD", bar(t1, 1.1100, 1.1110, 1.1090, 1.1105))

    fx_ = st.fills[-1]
    assert fx_.side == "sell" and fx_.reason == "signal"
    assert fx_.price == pytest.approx(1.1098335, rel=1e-12)                   # 1.11 x (1 - 1.5 bps)
    assert fx_.fee == pytest.approx(1.1098335, rel=1e-12)
    assert fx_.slippage_bps == pytest.approx(1.5, rel=1e-9)
    (t,) = st.closed
    financing = -0.02 * 11_001.65 * 2 / 365                                    # = -1.2056602739726...
    booked = 10_000 * (1.1098335 - 1.100165) - 1.1098335 + financing         # 96.685 - fee - financing
    assert t.side == 1 and t.exit_reason == "signal"
    assert t.financing == pytest.approx(financing, rel=1e-9) and t.financing == pytest.approx(-1.205660274, rel=1e-9)
    assert t.fees == pytest.approx(2.2099985, rel=1e-12)
    assert t.pnl == pytest.approx(booked - 1.100165, rel=1e-9)
    assert t.pnl == pytest.approx(93.269341226, rel=1e-9)
    assert t.net_ret == pytest.approx(t.pnl / 11_001.65, rel=1e-9)
    assert st.cash == pytest.approx(10_000 + t.pnl, rel=1e-12)
    assert not st.positions


def test_margin_short_usdjpy_target_converts_at_exit_mid():
    st, b = margin_state(), broker("USD/JPY")
    o = entry("USD/JPY", "sell", 1_000, 150.0, stop=152.0, target=147.0)
    st.add_order(o)
    b.process_bar(st, "USD/JPY", bar(T0, 150.0, 150.5, 149.5, 150.2))

    (f,) = st.fills
    assert f.side == "sell" and f.reason == "entry"
    assert f.price == pytest.approx(149.9775, rel=1e-12)                       # a short sells below the mid
    assert f.fee == pytest.approx(1_000 * 149.9775 * 0.0001 / 150, rel=1e-12)  # 14.99775 JPY = 0.099985 USD
    assert f.fee == pytest.approx(0.099985, rel=1e-12)
    assert f.slippage_bps == pytest.approx(1.5, rel=1e-9)                      # a cost, so positive for a short too
    assert st.cash == pytest.approx(10_000 - 0.099985, rel=1e-14)
    pos = st.positions["USD/JPY"]
    assert pos.side == -1 and pos.entry_price == pytest.approx(149.9775, rel=1e-12)

    t1 = T0 + pd.Timedelta(days=3)
    b.process_bar(st, "USD/JPY", bar(t1, 148.0, 148.2, 146.5, 146.8))         # low 146.5 <= target 147

    (t,) = st.closed
    fe = st.fills[-1]
    assert t.exit_reason == "target" and fe.reason == "target" and fe.side == "buy"
    assert t.exit_price == pytest.approx(147.02205, rel=1e-12)                 # covers above the 147 level
    assert fe.slippage_bps == pytest.approx(1.5, rel=1e-9)
    conv = 1 / 147                                                             # at the exit mid, not the fill
    assert fe.fee == pytest.approx(1_000 * 147.02205 * 0.0001 * conv, rel=1e-12)
    assert fe.fee == pytest.approx(0.100015, rel=1e-12)
    financing = 0.01 * 1_000 * 149.9775 * 3 / 365 * conv                        # 3 calendar days, short earns 1 %/yr
    assert t.financing == pytest.approx(financing, rel=1e-12) and t.financing == pytest.approx(0.0838565837, rel=1e-9)
    gross = 1_000 * (149.9775 - 147.02205) * conv                              # 2955.45 JPY
    assert gross == pytest.approx(20.105102041, rel=1e-9)
    assert t.side == -1 and t.fees == pytest.approx(0.2, rel=1e-12)
    assert t.pnl == pytest.approx(gross - 0.100015 + financing - 0.099985, rel=1e-12)
    assert t.net_ret == pytest.approx(t.pnl / 1_000, rel=1e-12)          # on the 1000 USD committed at entry
    assert t.fx_rate == conv
    assert st.cash == pytest.approx(10_000 + t.pnl, rel=1e-12)
    # the exchange-side order the target became is a buy
    assert st.touched[-1].side == "buy" and st.touched[-1].reason == "target" and st.touched[-1].status == "filled"


def test_margin_short_signal_exit_at_open():
    st, b = margin_state(), broker("EUR/USD")
    st.add_order(entry("EUR/USD", "sell", 10_000, 1.1))
    b.process_bar(st, "EUR/USD", bar(T0, 1.1, 1.101, 1.099, 1.1))
    t1 = T0 + pd.Timedelta(days=1)
    st.add_order(Order("EUR/USD", "buy", 10_000, "signal", "k", T0))
    b.process_bar(st, "EUR/USD", bar(t1, 1.09, 1.091, 1.089, 1.09))
    (t,) = st.closed
    assert st.fills[-1].side == "buy"
    assert t.exit_price == pytest.approx(1.09 * 1.00015, rel=1e-12)
    financing = 0.01 * 10_000 * 1.1 * 0.99985 / 365
    assert t.financing == pytest.approx(financing, rel=1e-12)
    assert t.pnl == pytest.approx(10_000 * (1.1 * 0.99985 - 1.09 * 1.00015) - 10_000 * 1.09 * 1.00015 * 0.0001
                                  + financing - 10_000 * 1.1 * 0.99985 * 0.0001, rel=1e-12)
    assert t.pnl == pytest.approx(94.826326158, rel=1e-9)     # 96.715 - 1.0901635 + 0.3013247 - 1.099835


@pytest.mark.parametrize("o,h,l,stop_px", [(151.0, 152.5, 150.5, 152.0),   # touched intrabar: at the level
                                           (153.0, 153.5, 152.8, 153.0)])  # gapped through: at the open
def test_short_stop_at_level_or_open(o, h, l, stop_px):
    st, b = margin_state(), broker("USD/JPY")
    st.positions["USD/JPY"] = Position("USD/JPY", "k", 1_000, 150.0, T0, 152.0, 147.0, 0.1, side=-1)
    t1 = T0 + pd.Timedelta(days=1)
    b.process_bar(st, "USD/JPY", bar(t1, o, h, l, o))
    (t,) = st.closed
    assert t.exit_reason == "stop" and st.fills[-1].side == "buy"
    assert t.exit_price == pytest.approx(stop_px * 1.00015, rel=1e-12)
    assert t.pnl < 0


def test_short_stopped_on_its_entry_bar_pays_no_financing():
    st, b = margin_state(), broker("USD/JPY")
    st.add_order(entry("USD/JPY", "sell", 1_000, 150.0, stop=151.0))
    b.process_bar(st, "USD/JPY", bar(T0, 150.0, 151.5, 149.8, 151.2))        # fills at the open, then the high
    (t,) = st.closed
    assert t.exit_reason == "stop" and t.entry_ts == t.exit_ts and t.financing == 0.0
    assert t.entry_price == pytest.approx(149.9775, rel=1e-12) and t.exit_price == pytest.approx(151.0 * 1.00015)
    conv = 1 / 151.0
    exit_fee = 1_000 * 151.0 * 1.00015 * 0.0001 * conv
    assert t.pnl == pytest.approx(-1_000 * (151.0 * 1.00015 - 149.9775) * conv - exit_fee - 0.099985, rel=1e-12)
    assert st.cash == pytest.approx(10_000 + t.pnl, rel=1e-12)
    assert [f.side for f in st.fills] == ["sell", "buy"]


def test_short_target_gap_fills_at_open_and_stop_wins_when_both_touched():
    st, b = margin_state(), broker("USD/JPY")
    st.positions["USD/JPY"] = Position("USD/JPY", "k", 1_000, 150.0, T0, 152.0, 147.0, 0.1, side=-1)
    b.process_bar(st, "USD/JPY", bar(T0 + pd.Timedelta("4h"), 146.0, 146.5, 145.0, 146.2))
    assert st.closed[-1].exit_reason == "target"
    assert st.closed[-1].exit_price == pytest.approx(146.0 * 1.00015, rel=1e-12)   # min(open, target)

    st.positions["USD/JPY"] = Position("USD/JPY", "k", 1_000, 150.0, T0, 152.0, 147.0, 0.1, side=-1)
    b.process_bar(st, "USD/JPY", bar(T0 + pd.Timedelta("8h"), 150.0, 152.5, 146.5, 150.0))
    assert st.closed[-1].exit_reason == "stop"
    assert st.closed[-1].exit_price == pytest.approx(152.0 * 1.00015, rel=1e-12)

    # untouched: high below the stop, low above the target
    st.positions["USD/JPY"] = Position("USD/JPY", "k", 1_000, 150.0, T0, 152.0, 147.0, 0.1, side=-1)
    b.process_bar(st, "USD/JPY", bar(T0 + pd.Timedelta("12h"), 150.0, 151.9, 147.1, 150.0))
    assert "USD/JPY" in st.positions and len(st.closed) == 2


def test_long_stop_and_target_in_margin_account_keep_long_rules():
    st, b = margin_state(), broker("EUR/USD")
    st.positions["EUR/USD"] = Position("EUR/USD", "k", 10_000, 1.10, T0, 1.09, 1.12, 1.1)
    b.process_bar(st, "EUR/USD", bar(T0 + pd.Timedelta("4h"), 1.085, 1.095, 1.08, 1.09))   # gap below the stop
    assert st.closed[-1].exit_reason == "stop" and st.fills[-1].side == "sell"
    assert st.closed[-1].exit_price == pytest.approx(1.085 * 0.99985, rel=1e-12)


def test_exits_fill_before_entries_on_the_same_bar():
    st, b = margin_state(), broker("EUR/USD")
    st.positions["EUR/USD"] = Position("EUR/USD", "k", 10_000, 1.10, T0, None, None, 1.1)
    new_short = entry("EUR/USD", "sell", 5_000, 1.10, ts=T0 + pd.Timedelta("4h"))
    exit_long = Order("EUR/USD", "sell", 10_000, "signal", "k", T0)
    st.pending += [new_short, exit_long]                      # the entry is listed first on purpose
    b.process_bar(st, "EUR/USD", bar(T0 + pd.Timedelta("4h"), 1.10, 1.101, 1.099, 1.10))
    assert [(f.reason, f.side) for f in st.fills] == [("signal", "sell"), ("entry", "sell")]
    assert exit_long.status == "filled" and new_short.status == "filled"
    assert st.closed[0].side == 1
    pos = st.positions["EUR/USD"]
    assert pos.side == -1 and pos.qty == 5_000 and pos.entry_price == pytest.approx(1.1 * 0.99985, rel=1e-12)
    assert not st.pending


def test_spot_account_refuses_a_short_entry():
    st = SessionState(1, 1_000.0, 1_000.0, "active", None)
    o = entry("BTC/USDT", "sell", 1.0, 100.0)
    st.add_order(o)
    broker("BTC/USDT").process_bar(st, "BTC/USDT", bar(T0, 100.0, 101.0, 99.0, 100.0))
    assert o.status == "cancelled" and not st.positions and not st.fills and st.cash == 1_000.0
    assert any("cannot sell short" in j[2] for j in st.journal)


def test_spot_round_trip_unchanged():
    st, b = SessionState(1, 1_000.0, 1_000.0, "active", None), broker("BTC/USDT")
    st.add_order(entry("BTC/USDT", "buy", 2.0, 100.0))
    b.process_bar(st, "BTC/USDT", bar(T0, 100.0, 101.0, 99.0, 100.0))
    px_in = 100.0 * 1.00015
    assert st.cash == pytest.approx(1_000 - 2 * px_in * 1.0001, rel=1e-14)    # buying spends the notional
    st.add_order(Order("BTC/USDT", "sell", 2.0, "signal", "k", T0))
    b.process_bar(st, "BTC/USDT", bar(T0 + pd.Timedelta(days=5), 110.0, 111.0, 109.0, 110.0))
    (t,) = st.closed
    px_out = 110.0 * 0.99985
    assert t.financing == 0.0 and t.side == 1
    assert st.cash == pytest.approx(1_000 - 2 * px_in * 1.0001 + 2 * px_out * 0.9999, rel=1e-14)
    assert t.pnl == pytest.approx(st.cash - 1_000, rel=1e-12)


def test_margin_entry_skipped_without_balance():
    st = margin_state(0.0)
    o = entry("EUR/USD", "buy", 1_000, 1.1)
    st.add_order(o)
    broker("EUR/USD").process_bar(st, "EUR/USD", bar(T0, 1.1, 1.101, 1.099, 1.1))
    assert o.status == "cancelled" and not st.positions
    assert any("no balance" in j[2] for j in st.journal)


# ------------------------------------------------------------------------------ decide.plan_entries


def cfg_(**kw) -> PaperSettings:
    base = dict(risk_per_trade=0.01, max_position_frac=1.0, max_open_positions=5, max_daily_loss=1.0,
                kill_drawdown=0.99, max_trades_per_day=100, cost_margin=0.0, max_correlation=0.9,
                llm_veto=False, default_stop_atr=2.5, max_leverage=20.0)
    base.update(kw)
    return PaperSettings(**base)


def cand(sym, close, stop, side, conv=1.0, atr=0.01, range_frac=0.001, dollar_volume=1e9) -> Candidate:
    return Candidate(symbol=sym, strategy_key="k", strategy_description="", bar_ts=T0, close=close, stop=stop,
                     target=None, atr=atr, range_frac=range_frac, dollar_volume=dollar_volume,
                     regime="trend_lowvol", evidence=GOOD_EVIDENCE, context=lambda: {}, side=side, conv=conv)


def plan(st, cands, cfg=None, exposure=0.0, returns=None, costs=None, equity=10_000.0):
    syms = {c.symbol for c in cands}
    return plan_entries(st, cands, equity, cfg or cfg_(), costs or {s: COST for s in syms},
                        {s: None for s in syms}, {s: None for s in syms}, returns or {}, (True, ""), 0,
                        exposure=exposure)


def test_short_with_stop_above_close_is_sized_by_risk():
    st = margin_state()
    # stop 1.28125 above the 1.25 close: 2.5 % risk; 1 % of 10k at risk -> 4000 USD -> 3200 EUR/USD
    (o,) = plan(st, [cand("EUR/USD", 1.25, 1.28125, -1)])
    assert o.side == "sell" and o.is_entry and o.stop == 1.28125 and o.signal_price == 1.25
    assert o.qty == pytest.approx(3_200, rel=1e-12)
    (d,) = st.decisions
    assert d.decision == "taken" and d.side == -1 and d.stop == 1.28125
    assert "risk 2.5% to stop" in d.reason
    assert o.decision is d


def test_short_stop_below_close_is_replaced_by_atr_stop_above():
    st = margin_state()
    (o,) = plan(st, [cand("EUR/USD", 1.25, 1.20, -1, atr=0.01)])
    assert o.stop == pytest.approx(1.25 + 2.5 * 0.01, rel=1e-12)              # close + 2.5 ATR
    # stop_frac 0.025 / 1.25 = 2 %: 1 % risk -> 5000 USD -> 4000 units
    assert o.qty == pytest.approx(4_000, rel=1e-12)
    assert "risk 2.0% to stop" in st.decisions[0].reason


def test_short_without_usable_stop_is_rejected():
    st = margin_state()
    assert plan(st, [cand("EUR/USD", 1.25, None, -1, atr=float("nan"))]) == []
    assert st.decisions[0].decision == "rejected_risk" and st.decisions[0].side == -1


def test_short_usdjpy_sizes_in_account_currency_and_costs_in_quote():
    st = margin_state()
    cost = CostModel(fee=0.0001, half_spread=0.0001, slip_base=0.00005, impact_k=1.0)
    # stop 153 above 150: 2 % risk -> 5000 USD notional -> 5000 USD/JPY units (USD base)
    c = cand("USD/JPY", 150.0, 153.0, -1, conv=1 / 150, range_frac=0.01, dollar_volume=7.5e7)
    (o,) = plan(st, [c], costs={"USD/JPY": cost})
    assert o.side == "sell" and o.qty == pytest.approx(5_000, rel=1e-12)
    # the cost model sees the order in JPY (750k against 75M JPY of volume): impact 0.01 x sqrt(1 %)
    d = st.decisions[0]
    assert d.est_cost_bps == pytest.approx(2 * (0.0001 + 0.0001 + 0.00005 + 0.01 * 0.1) * 1e4, rel=1e-9)
    assert d.est_cost_bps == pytest.approx(25.0, rel=1e-9)


def test_margin_leverage_cap_counts_exposure_and_reserved_entries():
    st = margin_state()
    # a pending short entry reserves its notional too (spot only reserves buys)
    st.pending.append(entry("GBP/USD", "sell", 400, 1.25))
    (o,) = plan(st, [cand("EUR/USD", 1.25, 1.28125, -1)], cfg=cfg_(max_leverage=1.0), exposure=9_000)
    # room = 1 x 10k - 9000 open - 500 reserved = 500 USD -> 400 units, not the 3200 risk sizing wants
    assert o.qty == pytest.approx(400, rel=1e-12)

    st = margin_state()
    assert plan(st, [cand("EUR/USD", 1.25, 1.28125, -1)], cfg=cfg_(max_leverage=1.0), exposure=10_000) == []
    (d,) = st.decisions
    assert d.decision == "rejected_limit" and d.reason == "max leverage (1x) in use" and d.side == -1


def test_leverage_room_shrinks_with_orders_placed_on_the_same_bar():
    st = margin_state()
    cands = [cand("EUR/USD", 1.25, 1.28125, -1), cand("GBP/USD", 1.25, 1.20, 1)]   # 2.5 % and 4 % stops
    orders = plan(st, cands, cfg=cfg_(max_leverage=1.0), exposure=6_000)
    # EUR/USD takes the 4000 USD of room left; nothing remains for GBP/USD
    assert [(o.symbol, o.side) for o in orders] == [("EUR/USD", "sell")]
    assert orders[0].qty == pytest.approx(3_200, rel=1e-12)
    assert [(d.symbol, d.decision, d.side) for d in st.decisions] == [("EUR/USD", "taken", -1),
                                                                       ("GBP/USD", "rejected_limit", 1)]
    assert "max leverage" in st.decisions[1].reason


def test_leverage_above_one_sizes_beyond_equity():
    st = margin_state()
    # 0.5 % stop, 1 % risk -> 20k USD wanted (max_position_frac 3 -> 30k); 5x of 10k minus 2k open = 48k room
    (o,) = plan(st, [cand("EUR/USD", 1.25, 1.24375, 1)], cfg=cfg_(max_leverage=5.0, max_position_frac=3.0),
                exposure=2_000)
    assert o.side == "buy" and o.qty == pytest.approx(16_000, rel=1e-9)


def _dollar_returns(n=60):
    rng = np.random.default_rng(0)
    idx = pd.date_range("2025-12-01", periods=n, freq="4h", tz="UTC")
    eur = pd.Series(rng.normal(0, 0.001, n), index=idx)
    chf = -eur + pd.Series(rng.normal(0, 0.0001, n), index=idx)    # USD/CHF moves against EUR/USD
    return {"EUR/USD": eur, "USD/CHF": chf}


def test_correlated_is_sign_aware():
    r = _dollar_returns()
    # long EUR/USD + short USD/CHF: one bet against the dollar
    assert correlated("USD/CHF", ["EUR/USD"], r, 0.9, -1, {"EUR/USD": 1}) == "EUR/USD"
    assert correlated("USD/CHF", ["EUR/USD"], r, 0.9, 1, {"EUR/USD": -1}) == "EUR/USD"
    # long both is a hedge, and so is short both
    assert correlated("USD/CHF", ["EUR/USD"], r, 0.9, 1, {"EUR/USD": 1}) is None
    assert correlated("USD/CHF", ["EUR/USD"], r, 0.9, -1, {"EUR/USD": -1}) is None
    # without sides (spot) only the raw correlation counts
    assert correlated("USD/CHF", ["EUR/USD"], r, 0.9) is None
    assert correlated("EUR/USD", ["EUR/USD"], r, 0.9) == "EUR/USD"


def test_plan_entries_rejects_same_dollar_bet_but_not_hedge():
    r = _dollar_returns()
    for side, flagged in ((-1, True), (1, False)):
        st = margin_state()
        st.positions["EUR/USD"] = Position("EUR/USD", "k", 1_000, 1.1, T0, None, None, 0.1, side=1)
        orders = plan(st, [cand("USD/CHF", 0.9, None, side, conv=1 / 0.9)], returns=r, exposure=1_100)
        d = st.decisions[0]
        if flagged:
            assert orders == [] and d.decision == "rejected_limit"
            assert d.reason == "returns correlate > 0.9 with EUR/USD"
        else:
            assert len(orders) == 1 and d.decision == "taken"


def test_plan_entries_uses_side_of_pending_entry_for_correlation():
    r = _dollar_returns()
    st = margin_state()
    st.pending.append(entry("EUR/USD", "sell", 1_000, 1.1))      # short EUR/USD waiting for the open
    plan(st, [cand("USD/CHF", 0.9, None, 1, conv=1 / 0.9)], returns=r)          # long USD/CHF: long dollar twice
    assert st.decisions[0].decision == "rejected_limit" and "EUR/USD" in st.decisions[0].reason


@pytest.mark.parametrize("second_side,flagged", [(1, True), (-1, False)])
def test_plan_entries_uses_side_of_order_placed_on_the_same_bar_for_correlation(second_side, flagged):
    """An order placed earlier in the same call is held in the direction it trades.

    Short EUR/USD then long USD/CHF is long the dollar twice (reject); short both is a hedge (take).
    """
    r = _dollar_returns()
    st = margin_state()
    first = cand("EUR/USD", 1.1, 1.111, -1)       # 1 % stop: ranks first
    second = cand("USD/CHF", 0.9, 0.9 + 0.018 * -second_side, second_side, conv=1 / 0.9)    # 2 % stop
    orders = plan(st, [second, first], returns=r)
    assert orders[0].symbol == "EUR/USD" and orders[0].side == "sell"
    d = st.decisions[1]
    assert d.symbol == "USD/CHF"
    if flagged:
        assert d.decision == "rejected_limit" and d.reason == "returns correlate > 0.9 with EUR/USD"
    else:
        assert d.decision == "taken", d.reason


# ------------------------------------------------------------------------------- core.SessionCore


class Scripted(Strategy):
    """Signals on chosen bar numbers; the inverted pair (the short side) gets its own set."""
    key = "scripted"
    name = "Scripted"
    category = "trend"
    description = "signals on chosen bars"
    defaults = {"long": (), "short": (), "long_exit": (), "short_exit": (), "short_stops": {}}

    def generate(self, df):
        inverted = df["close"].iloc[0] < 1        # real prices are ~1.10, the inverted pair's ~0.91
        p = self.params
        entries, exits = (p["short"], p["short_exit"]) if inverted else (p["long"], p["long_exit"])
        n = len(df)
        stop = np.full(n, np.nan)
        if inverted:
            for i, s in p["short_stops"].items():
                stop[i] = 1 / s                   # a stop above the real price is below the inverted one
        return pd.DataFrame({"entry": [i in entries for i in range(n)], "exit": [i in exits for i in range(n)],
                             "stop": stop}, index=df.index)


def fx_frame(n=60, price=1.10) -> pd.DataFrame:
    idx = pd.date_range("2026-01-05", periods=n, freq="4h", tz="UTC")
    return pd.DataFrame({"open": price, "high": price + 0.001, "low": price - 0.001, "close": price,
                         "volume": 1e6}, index=idx)


def fx_core(allow_short=True, cfg=None, **params) -> SessionCore:
    strat = Scripted(**params)
    run = StrategyRun("scripted", strat, strat.description, GOOD_EVIDENCE)
    return SessionCore("4h", cfg or cfg_(), [run], {"EUR/USD": fx_frame()}, {"EUR/USD": COST},
                       {"EUR/USD": None}, {"EUR/USD": None}, allow_short=allow_short)


def run_to(core, st, day, upto: int, start: int = 0):
    ts = core.bar_times(None)
    for t in ts[start: upto + 1]:
        core.process(st, day, t)
    return ts


def test_core_short_candidate_from_inverted_signals():
    core = fx_core(short=(30,), short_stops={30: 1.12})
    st, day = margin_state(), DayState(None, 10_000.0, 0)
    ts = run_to(core, st, day, 30)
    (d,) = st.decisions
    assert d.decision == "taken" and d.side == -1 and d.entry == 1.10
    assert d.stop == pytest.approx(1.12, rel=1e-12)                            # the strategy's own stop, above
    (o,) = st.pending
    assert o.side == "sell" and o.is_entry and o.stop == pytest.approx(1.12, rel=1e-12)
    # risk 0.02 / 1.1 of the close: 1 % of 10k -> 5500 USD -> 5000 units
    assert o.qty == pytest.approx(5_000, rel=1e-9)
    core.process(st, day, ts[31])
    pos = st.positions["EUR/USD"]
    assert pos.side == -1 and pos.entry_price == pytest.approx(1.10 * 0.99985, rel=1e-12)
    assert st.fills[-1].side == "sell"


def test_core_ignores_short_side_unless_allowed():
    core = fx_core(allow_short=False, short=(30,), short_stops={30: 1.12})
    assert "short_entry" not in core.signals[("scripted", "EUR/USD")]
    st, day = margin_state(), DayState(None, 10_000.0, 0)
    run_to(core, st, day, 32)
    assert not st.decisions and not st.pending and not st.positions


def test_core_long_and_short_on_the_same_bar_cancel_out():
    core = fx_core(long=(30,), short=(30,), short_stops={30: 1.12})
    st, day = margin_state(), DayState(None, 10_000.0, 0)
    run_to(core, st, day, 32)
    assert not st.decisions and not st.pending and not st.positions

    core = fx_core(long=(30,))                                       # the long alone is a candidate
    st, day = margin_state(), DayState(None, 10_000.0, 0)
    run_to(core, st, day, 30)
    assert [(d.side, d.decision) for d in st.decisions] == [(1, "taken")] and st.pending[0].side == "buy"


def test_core_short_trailing_stop_only_moves_down_and_short_exit_closes():
    core = fx_core(short=(30,), short_stops={30: 1.12, 33: 1.115, 34: 1.118, 35: 1.11},
                   long_exit=(37,), short_exit=(39,))
    st, day = margin_state(), DayState(None, 10_000.0, 0)
    ts = run_to(core, st, day, 31)
    pos = st.positions["EUR/USD"]
    assert pos.stop == pytest.approx(1.12, rel=1e-12)
    seen = []
    for i in range(32, 36):
        core.process(st, day, ts[i])
        seen.append(pos.stop)
    assert seen == pytest.approx([1.12, 1.115, 1.115, 1.11], rel=1e-12)     # 1.118 would loosen it: ignored

    for i in range(36, 39):
        core.process(st, day, ts[i])                                # the long side's exit (37) is not ours
    assert "EUR/USD" in st.positions and not st.pending
    core.process(st, day, ts[39])
    (o,) = st.pending
    assert (o.side, o.reason, o.qty) == ("buy", "signal", pos.qty)
    core.process(st, day, ts[40])
    (t,) = st.closed
    assert t.side == -1 and t.exit_reason == "signal" and st.fills[-1].side == "buy"
    assert t.exit_price == pytest.approx(1.10 * 1.00015, rel=1e-12)
    assert not st.positions


def test_core_kill_switch_covers_a_short_with_a_buy():
    core = fx_core(cfg=cfg_(kill_drawdown=0.15))
    st, day = margin_state(), DayState(None, 10_000.0, 0)
    ts = core.bar_times(None)
    st.positions["EUR/USD"] = Position("EUR/USD", "scripted", 5_000, 1.10, ts[19], None, None, 0.55, side=-1)
    st.equity_peak = 20_000.0                                       # equity 10k is 50 % below the peak
    pend = entry("GBP/USD", "buy", 100, 1.25)
    st.pending.append(pend)
    core.process(st, day, ts[20])
    assert st.status == "killed" and pend.status == "cancelled"
    (o,) = st.pending
    assert (o.symbol, o.side, o.reason, o.qty) == ("EUR/USD", "buy", "kill", 5_000)
    core.process(st, day, ts[21])
    (t,) = st.closed
    assert t.side == -1 and t.exit_reason == "kill" and st.fills[-1].side == "buy"
    assert not st.positions


def test_core_marks_margin_equity_and_exposure_in_account_currency():
    core = fx_core(short=(30,), short_stops={30: 1.12})
    st, day = margin_state(), DayState(None, 10_000.0, 0)
    run_to(core, st, day, 31)
    ts, equity, cash, exposure, n = st.equity_marks[-1]
    pos = st.positions["EUR/USD"]
    assert n == 1 and cash == st.cash
    assert exposure == pytest.approx(pos.qty * 1.10, rel=1e-12)              # notional, not cash spent
    assert equity == pytest.approx(st.cash - pos.qty * (1.10 - pos.entry_price), rel=1e-12)
    assert cash == pytest.approx(10_000 - pos.entry_fee, rel=1e-14)


# --------------------------------------------------------------------------------------- reconcile


def _margin_ledger_run() -> SessionState:
    st, b = margin_state(), broker("EUR/USD", "USD/JPY", "GBP/USD")
    t1, t2 = T0 + pd.Timedelta(days=2), T0 + pd.Timedelta(days=3)
    st.add_order(entry("EUR/USD", "buy", 10_000, 1.1))
    st.add_order(entry("USD/JPY", "sell", 1_000, 150.0, target=147.0))
    b.process_bar(st, "EUR/USD", bar(T0, 1.1, 1.101, 1.099, 1.1))
    b.process_bar(st, "USD/JPY", bar(T0, 150.0, 150.5, 149.5, 150.0))
    st.add_order(Order("EUR/USD", "sell", 10_000, "signal", "k", T0))
    b.process_bar(st, "EUR/USD", bar(t1, 1.09, 1.091, 1.089, 1.09))           # a losing long
    b.process_bar(st, "USD/JPY", bar(t1, 148.0, 148.2, 146.5, 147.0))         # a winning short (target)
    st.add_order(entry("GBP/USD", "sell", 2_000, 1.25, ts=t2))
    b.process_bar(st, "GBP/USD", bar(t2, 1.25, 1.251, 1.249, 1.25))           # still open
    assert len(st.closed) == 2 and list(st.positions) == ["GBP/USD"]
    return st


def _ledger(st: SessionState):
    fills = [(f.symbol, f.side, dec(f.qty), dec(f.price), dec(f.fee), f.ts, dec(f.slippage_bps)) for f in st.fills]
    positions = [(s, p.side, dec(p.qty), dec(p.entry_fee)) for s, p in st.positions.items()]
    trades = [(t.symbol, t.side, dec(t.qty), t.entry_ts, t.exit_ts, dec(t.entry_price), dec(t.exit_price),
               dec(t.fees), dec(t.financing), dec(t.pnl), dec(t.fx_rate), dec(t.financing_rate)) for t in st.closed]
    return fills, positions, trades


def test_reconcile_margin_consistent_ledger_is_clean():
    st = _margin_ledger_run()
    fills, positions, trades = _ledger(st)
    assert any(t[8] != 0 for t in trades)                     # financing is part of what gets checked
    assert reconcile.compare_margin(D(10_000), dec(st.cash), fills, positions, trades, dec(st.cash), "USD") == []


def test_reconcile_margin_reports_balance_fee_and_signed_position_gaps():
    st = _margin_ledger_run()
    fills, positions, trades = _ledger(st)
    cash = dec(st.cash)

    problems = reconcile.compare_margin(D(10_000), cash + 1, fills, positions, trades, cash + 1, "USD")
    assert len(problems) == 1 and problems[0].startswith(f"balance {cash + 1:.6f} but trades imply ")

    problems = reconcile.compare_margin(D(10_000), cash, fills, positions, trades, cash - 1, "USD")
    assert problems == [f"balance {cash:.6f} but the last equity mark has {cash - 1:.6f}"]

    overcharged = [(*f[:4], f[4] + D("0.5"), *f[5:]) if k == 0 else f for k, f in enumerate(fills)]
    problems = reconcile.compare_margin(D(10_000), cash, overcharged, positions, trades, cash, "USD")
    assert len(problems) == 1 and problems[0].startswith("fills charged")

    # the open GBP/USD short stored as a long: same quantity, wrong sign
    flipped = [(s, -side, qty, fee) for s, side, qty, fee in positions]
    problems = reconcile.compare_margin(D(10_000), cash, fills, flipped, trades, cash, "USD")
    assert problems == ["GBP/USD: position 2000.0 but fills imply -2000.0"]

    # a fill missing from the ledger: the position no longer nets to zero
    problems = reconcile.compare_margin(D(10_000), cash, fills[:-1], positions, trades, cash, "USD")
    assert "GBP/USD: position -2000.0 but fills imply 0" in problems


def test_reconcile_margin_recomputes_each_trade_from_its_fills(monkeypatch):
    st = _margin_ledger_run()
    fills, positions, trades = _ledger(st)
    cash = dec(st.cash)
    jpy = next(k for k, t in enumerate(trades) if t[0] == "USD/JPY")
    t = trades[jpy]

    # a trade whose exit price is not the one its fill recorded
    bad = [*trades[:jpy], (*t[:6], t[6] + 1, *t[7:]), *trades[jpy + 1:]]
    problems = reconcile.compare_margin(D(10_000), cash, fills, positions, bad, cash, "USD")
    assert len(problems) == 1 and "have no matching fills" in problems[0]

    # P&L that does not follow from its fills
    bad = [*trades[:jpy], (*t[:9], t[9] + 2, *t[10:]), *trades[jpy + 1:]]
    problems = reconcile.compare_margin(D(10_000), cash + 2, fills, positions, bad, cash + 2, "USD")
    assert len(problems) == 1 and "but its fills imply" in problems[0]

    # financing that does not follow from its rate and the days held (P&L and balance moved with it)
    bad = [*trades[:jpy], (*t[:8], t[8] * 100 + 50, t[9] + t[8] * 99 + 50, *t[10:]), *trades[jpy + 1:]]
    moved = cash + t[8] * 99 + 50
    problems = reconcile.compare_margin(D(10_000), moved, fills, positions, bad, moved, "USD")
    assert len(problems) == 1 and problems[0].startswith(f"USD/JPY trade {t[3]:%Y-%m-%d %H:%M}: financing")


def test_reconcile_catches_a_conversion_bug_in_the_shared_fx_helper(monkeypatch):
    # the broker converts with fx.quote_to_account; reconciliation must not trust that same helper
    from trading import fx

    monkeypatch.setattr(fx, "quote_to_account", lambda symbol, price, account: price if symbol == "USD/JPY" else 1.0)
    st = _margin_ledger_run()
    fills, positions, trades = _ledger(st)
    problems = reconcile.compare_margin(D(10_000), dec(st.cash), fills, positions, trades, dec(st.cash), "USD")
    assert any(p.startswith("USD/JPY trade") and "converted at" in p for p in problems), problems


# ------------------------------------------------------------------------------------------ alerts


def test_alert_messages_for_short_entry_and_cover(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    o = Order("EUR/USD", "sell", 5_000, "entry", "scripted", T0, stop=1.12, target=1.05)
    rep = StepReport(1, opened=[FillEvent(o, "EUR/USD", "sell", T0, 5_000, 1.09985, 0.55, "entry")],
                     closed=[ClosedTrade("USD/JPY", "scripted", T0, T0, 1_000, 149.9775, 147.02205, 0.2, 19.97,
                                         0.0196, "target", -1, 0.08),
                             ClosedTrade("GBP/USD", "scripted", T0, T0, 100, 1.25, 1.24, 0.01, -1.01, -0.0081,
                                         "stop", 1, -0.01)])

    class Sess:
        id, name, timeframe = 4, None, "4h"

    msgs = alerts.messages(Sess, rep)
    assert msgs[0] == "[session 4 4h] SELL SHORT EUR/USD 5000 @ 1.09985 (scripted), stop 1.12, target 1.05"
    assert msgs[1] == "[session 4 4h] BUY TO COVER USD/JPY @ 147.022 (target): +19.97 (+1.96% after costs)"
    assert msgs[2] == "[session 4 4h] SELL GBP/USD @ 1.24 (stop): -1.01 (-0.81% after costs)"
    assert len(msgs) == 3
