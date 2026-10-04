"""Read-only dashboard over paper sessions and validation results.

Start it with `trading dashboard` (needs the ui extra: pip install -e ".[ui]").
It only reads the database; trading itself runs in `trading paper run`.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from trading.config import get_settings
from trading.live import outcomes, report

st.set_page_config(page_title="Paper trading", layout="wide")

# categorical slot 1 of the reference palette, stepped per theme; grey for reference lines
SERIES = {"light": "#2a78d6", "dark": "#3987e5"}
REFERENCE = "#8a8985"
STATUS = {"active": ("green", ":material/play_circle:"), "stopped": ("gray", ":material/stop_circle:"),
          "killed": ("red", ":material/dangerous:")}


def series_color() -> str:
    theme = getattr(getattr(st.context, "theme", None), "type", None)
    return SERIES.get(theme or "light", SERIES["light"])


@st.cache_data(ttl=20)
def _sessions() -> pd.DataFrame:
    return report.sessions()


@st.cache_data(ttl=20)
def _session_data(session_id: int, budget: float) -> dict:
    return {
        "summary": report.summary(session_id, budget),
        "equity": report.equity(session_id),
        "positions": report.positions(session_id),
        "trades": report.trades(session_id),
        "decisions": report.decisions(session_id),
        "journal": report.journal(session_id),
        "outcomes": outcomes.outcomes(session_id),
    }


@st.cache_data(ttl=60)
def _verdicts(exchange: str) -> pd.DataFrame:
    return report.verdicts(exchange)


TOOLTIP = [alt.Tooltip("ts:T", title="Bar", format="%Y-%m-%d %H:%M"),
           alt.Tooltip("equity:Q", title="Equity", format=",.2f"),
           alt.Tooltip("drawdown:Q", title="Drawdown", format=".1%"),
           alt.Tooltip("open_positions:Q", title="Open positions")]
Y_AXIS_WIDTH = 70        # the same on both panels, so their time axes line up


def _with_crosshair(base: alt.Chart, marks: list, color: str, y: str) -> alt.LayerChart:
    hover = alt.selection_point(fields=["ts"], nearest=True, on="pointerover", empty=False, clear="pointerout")
    shown = alt.condition(hover, alt.value(1), alt.value(0))
    rule = base.mark_rule(color=REFERENCE, strokeWidth=1).encode(opacity=shown, tooltip=TOOLTIP).add_params(hover)
    point = base.mark_point(size=70, filled=True, color=color).encode(y=f"{y}:Q", opacity=shown)
    return alt.layer(*marks, rule, point)


def equity_chart(eq: pd.DataFrame, budget: float) -> alt.LayerChart:
    color = series_color()
    base = alt.Chart(eq.reset_index()).encode(x=alt.X("ts:T", title=None))
    line = base.mark_line(strokeWidth=2, color=color).encode(
        y=alt.Y("equity:Q", title="Equity", scale=alt.Scale(zero=False),
                axis=alt.Axis(format=",.0f", minExtent=Y_AXIS_WIDTH, maxExtent=Y_AXIS_WIDTH)))
    budget_rule = alt.Chart(pd.DataFrame({"budget": [budget]})).mark_rule(
        color=REFERENCE, strokeDash=[4, 4], strokeWidth=1).encode(y="budget:Q")
    return _with_crosshair(base, [budget_rule, line], color, "equity").properties(height=320)


def drawdown_chart(eq: pd.DataFrame) -> alt.LayerChart:
    color = series_color()
    base = alt.Chart(eq.reset_index()).encode(x=alt.X("ts:T", title=None))
    area = base.mark_area(color=color, opacity=0.25, line={"color": color, "strokeWidth": 2}).encode(
        y=alt.Y("drawdown:Q", title="Drawdown",
                axis=alt.Axis(format=".0%", minExtent=Y_AXIS_WIDTH, maxExtent=Y_AXIS_WIDTH)))
    return _with_crosshair(base, [area], color, "drawdown").properties(height=150)


def fmt_pct(v) -> str:
    return "-" if v is None or pd.isna(v) else f"{v * 100:.1f}%"


def fmt_num(v, digits: int = 2) -> str:
    if v is None or pd.isna(v):
        return "-"
    return "∞" if v == float("inf") else f"{v:,.{digits}f}"


DATETIME = "YYYY-MM-DD HH:mm"
LABELS = {
    "id": "ID", "name": "Name", "mode": "Mode", "timeframe": "TF", "status": "Status", "budget": "Budget",
    "trades": "Trades", "open_positions": "Open", "stop_reason": "Stop reason", "symbol": "Symbol",
    "strategy_key": "Strategy", "strategy": "Strategy", "qty": "Qty", "avg_price": "Entry price",
    "entry_price": "Entry price", "exit_price": "Exit price", "last_price": "Last", "stop": "Stop",
    "target": "Target", "exit_reason": "Exit", "decision": "Decision", "decision_reason": "Reason",
    "regime": "Regime", "entry": "Entry", "kind": "Kind", "message": "Message", "oos_trades": "OOS trades",
    "run_id": "Run", "failed_checks": "Failed checks", "cash": "Cash", "exposure": "Exposure",
    "side": "Side", "exchange": "Market", "account": "Account",
    "financing": st.column_config.NumberColumn("Financing", format="%.2f",
                                               help="Overnight financing (forex swaps) earned (+) or paid (-)"),
    "ts": st.column_config.DatetimeColumn("Bar", format=DATETIME),
    "ret": st.column_config.NumberColumn("Return", format="percent"),
    "equity": st.column_config.NumberColumn("Equity", format="%.2f"),
    "drawdown": st.column_config.NumberColumn("Drawdown", format="percent"),
    "started_at": st.column_config.DatetimeColumn("Started", format=DATETIME),
    "last_bar_ts": st.column_config.DatetimeColumn("Last bar", format=DATETIME),
    "opened_at": st.column_config.DatetimeColumn("Opened", format=DATETIME),
    "entry_ts": st.column_config.DatetimeColumn("Entry", format=DATETIME),
    "exit_ts": st.column_config.DatetimeColumn("Exit", format=DATETIME),
    "bar_ts": st.column_config.DatetimeColumn("Bar", format=DATETIME),
    "unrealized": st.column_config.NumberColumn("Unrealized", format="%.2f"),
    "value": st.column_config.NumberColumn("Value", format="%.2f"),
    "pnl": st.column_config.NumberColumn("P&L", format="%.2f"),
    "net_ret": st.column_config.NumberColumn("Net return", format="percent"),
    "fees": st.column_config.NumberColumn("Fees", format="%.2f"),
    "expected_edge_bps": st.column_config.NumberColumn("Edge bps", format="%.0f"),
    "est_cost_bps": st.column_config.NumberColumn("Cost bps", format="%.0f"),
    "net_edge_bps": st.column_config.NumberColumn("Net bps", format="%.0f"),
    "llm_verdict": st.column_config.JsonColumn("LLM review"),
    "passed": st.column_config.CheckboxColumn("Passed"),
    "max_drawdown": st.column_config.NumberColumn("Max DD", format="percent"),
    "profit_factor": st.column_config.NumberColumn("PF", format="%.2f"),
    "holdout_pf": st.column_config.NumberColumn("Holdout PF", format="%.2f"),
    "deflated_sharpe": st.column_config.NumberColumn("DSR", format="%.2f"),
    "avg_net_bps": st.column_config.NumberColumn("Net bps", format="%.1f"),
    "created_at": st.column_config.DatetimeColumn("Validated", format=DATETIME),
    "outcome": "Outcome",
    "outcome_ret": st.column_config.NumberColumn("Would-be return", format="percent",
                                                 help="This signal replayed as one trade under the session's rules"),
    "llm_pick": st.column_config.CheckboxColumn("LLM pick", help="Picked by the LLM shadow selector (never traded)"),
    "win_rate": st.column_config.NumberColumn("Win rate", format="percent"),
    "ci95_bps": st.column_config.NumberColumn("± 95%", format="%.0f",
                                              help="The average is likely within this range of the value shown"),
    "group": "Group",
    "open": "Still open",
}


def table(df: pd.DataFrame, **overrides) -> None:
    config = {c: LABELS[c] for c in df.columns if c in LABELS}
    st.dataframe(df, hide_index=True, use_container_width=True, column_config={**config, **overrides})


def session_view(row: pd.Series) -> None:
    data = _session_data(int(row["id"]), float(row["budget"]))
    s, eq = data["summary"], data["equity"]
    color, icon = STATUS.get(row["status"], ("gray", None))
    st.subheader(f"Session {row['id']}" + (f" · {row['name']}" if row["name"] else ""))
    st.badge(row["status"], icon=icon, color=color)
    st.caption(f"{row['mode']} · {row['exchange']} {row['account']} · {row['timeframe']} · budget "
               f"{row['budget']:,.0f} · started "
               f"{row['started_at']:%Y-%m-%d %H:%M} UTC · last bar "
               + (f"{row['last_bar_ts']:%Y-%m-%d %H:%M} UTC" if pd.notna(row["last_bar_ts"]) else "-")
               + (f" · {row['stop_reason']}" if row["stop_reason"] else "")
               + (f" · fees paid {s['fees']:,.2f}" if s.get("fees") else ""))

    closed = "Closed trades only; trend strategies keep their winners open, see Open P&L."
    cols = st.columns(6)
    cols[0].metric("Equity", fmt_num(s["equity"]), fmt_pct(s["return"]))
    cols[1].metric("Max drawdown", fmt_pct(s["max_drawdown"]))
    cols[2].metric(f"Open P&L ({s['open_positions']} open)", fmt_num(s["unrealized"]),
                   help="Unrealized profit of open positions at the last close.")
    cols[3].metric("Closed trades", s["trades"])
    cols[4].metric("Win rate (closed)", fmt_pct(s.get("win_rate")), help=closed)
    cols[5].metric("Profit factor (closed)", fmt_num(s.get("profit_factor")), help=closed)

    tabs = st.tabs(["Equity", "Open positions", "Trades", "Decisions", "Outcomes", "Journal"])
    with tabs[0]:
        if len(eq) < 2:
            st.info("No equity history yet: the session has not processed a bar.")
        else:
            st.caption("Dashed line: starting budget. Hover for the values at a bar.")
            st.altair_chart(equity_chart(eq, float(row["budget"])), use_container_width=True)
            st.altair_chart(drawdown_chart(eq), use_container_width=True)
            with st.expander("Equity table"):
                table(eq.reset_index().iloc[::-1])
    with tabs[1]:
        if len(data["positions"]):
            table(data["positions"])
        else:
            st.info("No open positions.")
    with tabs[2]:
        if len(data["trades"]):
            table(data["trades"].iloc[::-1])
        else:
            st.info("No closed trades yet.")
    with tabs[3]:
        dec, counts = data["decisions"], s["decisions"]
        if not len(dec):
            st.info("No signals yet. Every candidate is recorded here, taken or not, with the reason.")
        else:
            st.caption(" · ".join(f"{k}: {v}" for k, v in counts.items()))
            kinds = st.multiselect("Decision", sorted(counts), default=sorted(counts))
            table(dec[dec["decision"].isin(kinds)])
    with tabs[4]:
        outcomes_view(data["outcomes"])
    with tabs[5]:
        if len(data["journal"]):
            table(data["journal"], ts=st.column_config.DatetimeColumn("Logged", format="YYYY-MM-DD HH:mm:ss"))
        else:
            st.info("Journal is empty.")


def outcomes_view(df: pd.DataFrame) -> None:
    if not len(df):
        st.info("No outcomes yet. They are scored after each run step, at the end of a replay, "
                "or with `trading paper outcomes <id>`.")
        return
    per_trade = st.column_config.NumberColumn("Avg net bps (per trade)", format="%.0f")
    st.markdown("**What each kind of decision led to**")
    st.caption("Every signal replayed as one trade under the session's rules. Rejected and vetoed rows show what "
               "those trades would have made; open trades are marked at the last close.")
    table(outcomes.by_decision(df), avg_net_bps=per_trade)
    cmp = outcomes.shadow_comparison(df)
    st.markdown("**LLM shadow selector vs the code**")
    if not len(cmp):
        st.info("No shadow picks yet: they need `llm_shadow` on, Ollama running and a live paper session.")
        return
    picks = int(cmp.loc[cmp["group"] == "LLM picked", "trades"].iloc[0])
    st.caption("Same bars, same candidates, same rules: only the choice differs. "
               + (f"{picks} LLM picks so far: too few to judge, aim for 100+." if picks < 100 else ""))
    table(cmp, avg_net_bps=per_trade)


def sessions_page() -> None:
    df = _sessions()
    if not len(df):
        st.info("No sessions yet. Create one with `trading paper start -t 4h`, or try "
                "`trading paper replay -t 4h --from 2025-06-01`.")
        return
    labels = {int(r.id): f"#{r.id} {r.name or r.mode} ({r.exchange} {r.timeframe})" for r in df.itertuples()}
    chosen = st.sidebar.selectbox("Session", list(labels), format_func=labels.get)
    with st.expander(f"All sessions ({len(df)})", expanded=False):
        table(df)
    session_view(df[df["id"] == chosen].iloc[0])


def validation_page() -> None:
    s = get_settings()
    names = list(s.markets)
    name = st.sidebar.radio("Market", names, index=names.index(s.active_market)) if len(names) > 1 else names[0]
    ex = s.markets[name].exchange
    df = _verdicts(ex)
    st.subheader(f"Latest validation verdicts · {ex}")
    st.caption("A new paper session trades only the strategies marked passed for its timeframe.")
    if not len(df):
        st.info(f"No validation results yet: run `trading --market {name} validate -t 4h`.")
        return
    for tf, part in df.groupby("timeframe", sort=False):
        st.markdown(f"**{tf}** · {int(part['passed'].sum())} of {len(part)} passed")
        table(part.drop(columns="timeframe"))


st.sidebar.title("Paper trading")
page = st.sidebar.radio("View", ["Sessions", "Validation"], label_visibility="collapsed")
if st.sidebar.button("Refresh", icon=":material/refresh:"):
    st.cache_data.clear()
st.sidebar.caption("Read-only. Data refreshes every 20 s; trading runs in `trading paper run`.")

try:
    if page == "Sessions":
        sessions_page()
    else:
        validation_page()
except Exception as e:  # noqa: BLE001 - show setup problems instead of a stack trace
    st.error(f"The dashboard hit an error: {e!r}")
    st.caption("After a `git pull`, restart `trading dashboard`: it keeps the code it started with. "
               "Otherwise: is the database running (`docker compose up -d`) and migrated (`trading migrate`)?")
