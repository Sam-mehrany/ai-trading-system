"""Runs in a separate process: load generated strategy code and check it.

    python -m trading.translate.check_worker <code.py> <candles.csv> <key>

Prints one JSON report on stdout. The parent enforces a timeout.
"""

from __future__ import annotations

import json
import math
import sys
import time
import traceback

import numpy as np
import pandas as pd


HINTS = {
    "truth value of a": "you used `if`/`and`/`or`/`not` on a whole Series. Use & | ~ with parentheses for "
                        "element-wise logic, np.where(...) for a ? b : c, or an explicit loop over numpy arrays "
                        "for bar-by-bar state",
    "unsupported operand": "check that both sides are Series/arrays of numbers (a None or a string slipped in?)",
    "KeyError": "a key is missing from `defaults` or the column name is wrong (columns: open high low close volume)",
    "attribute 'nz'": "Pine nz(x) is x.fillna(0) in pandas, not a ta function",
    "attribute 'na'": "Pine na(x) is x.isna() in pandas",
    "keyword argument 'method'": "fillna(method=...) was removed: use .ffill(). Never use bfill/backfill: "
                                 "it copies future values backwards (lookahead)",
    "has no attribute": "that function or attribute does not exist; use only the listed ta.* functions",
    "cannot reindex": "duplicate or misaligned index: build every Series with index=df.index",
}


def _explain(exc: BaseException, code: str) -> str:
    """Error message with the failing generated-code line and a targeted hint."""
    lines = code.splitlines()
    where = ""
    for frame in reversed(traceback.extract_tb(exc.__traceback__)):
        if frame.filename.startswith("<port"):
            src = lines[frame.lineno - 1].strip() if 0 < frame.lineno <= len(lines) else ""
            where = f" at line {frame.lineno}: `{src}`"
            break
    msg = f"{type(exc).__name__}: {exc}{where}"
    hint = next((h for k, h in HINTS.items() if k in msg), None)
    return msg + (f" -> hint: {hint}" if hint else "")


def run_checks(code: str, df: pd.DataFrame, key: str) -> dict:
    from trading.backtest.costs import CostModel
    from trading.backtest.engine import Market, Signals, simulate
    from trading.strategies.ports import UnsafeCode, load_strategy_class

    report: dict = {"ok": False, "errors": [], "warnings": [], "stats": {}}
    err = report["errors"]
    try:
        cls = load_strategy_class(code, key)
    except UnsafeCode as e:
        err.append(f"rejected by safety check: {e}")
        return report
    except Exception as e:
        err.append(f"code does not load: {_explain(e, code)}")
        return report

    try:
        sets = cls.param_sets()
    except Exception as e:
        err.append(f"param_sets()/valid() failed: {_explain(e, code)} (valid() may only use keys in defaults)")
        return report
    if len(sets) > 32:
        err.append(f"grid has {len(sets)} combinations; keep it to 12 or fewer")
    if cls.defaults and not cls.valid(dict(cls.defaults)):
        err.append("defaults are rejected by valid()")

    t0 = time.perf_counter()
    try:
        sig = cls().signals(df)
    except Exception as e:
        err.append(f"generate() raised {_explain(e, code)}")
        return report
    report["stats"]["seconds"] = round(time.perf_counter() - t0, 2)
    if len(sig) != len(df) or not sig.index.equals(df.index):
        err.append("returned frame is not aligned with df.index")
        return report

    n_entry = int(sig["entry"].sum())
    report["stats"]["entry_signals"] = n_entry
    report["stats"]["exit_signals"] = int(sig["exit"].sum())
    if n_entry == 0:
        err.append("no entry signals at all on 3 years of data: entry logic is probably wrong")

    for frac in (0.6, 0.85, 0.97):
        cut = int(len(df) * frac)
        try:
            part = cls().signals(df.iloc[:cut])
        except Exception as e:
            err.append(f"generate() fails on a shorter history: {e}")
            break
        a, b = part, sig.iloc[:cut]
        bad = [c for c in ("entry", "exit") if not a[c].equals(b[c])]
        bad += [c for c in ("stop", "target")
                if not np.allclose(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True, rtol=1e-9)]
        if bad:
            first = next(i for i in range(cut) if any(
                not (a[c].iloc[i] == b[c].iloc[i] or (pd.isna(a[c].iloc[i]) and pd.isna(b[c].iloc[i])))
                for c in bad))
            err.append(f"LOOKAHEAD: columns {bad} at bar {first} change when later bars are added "
                       "(uses future data: negative shift, centred window, or whole-series statistic)")
            break

    stops = sig["stop"][sig["entry"]].dropna()
    if len(stops) and (stops >= df["close"][stops.index]).mean() > 0.05:
        err.append("stop on entry bars is at/above the close; long stops must be below price")
    targets = sig["target"][sig["entry"]].dropna()
    if len(targets) and (targets <= df["close"][targets.index]).mean() > 0.05:
        err.append("target on entry bars is at/below the close; long targets must be above price")

    m = Market.from_df(df)
    res = simulate(m, Signals.from_df(sig), CostModel(0.001, 0.0001, 0.0001, 1.0))
    net = [t.net_ret for t in res.trades]
    report["stats"].update({
        "trades": len(res.trades),
        "avg_net_bps": round(float(np.mean(net)) * 1e4, 1) if net else None,
        "return": round(float(res.equity[-1] / res.capital - 1), 4),
    })
    if len(res.trades) < 3 and n_entry:
        report["warnings"].append(f"only {len(res.trades)} trades in 3 years")
    if report["stats"]["seconds"] > 20:
        report["warnings"].append("slow: >20 s per run; grid searches will take long")

    report["ok"] = not err
    return report


def main() -> None:
    code_path, csv_path, key = sys.argv[1:4]
    code = open(code_path, encoding="utf-8").read()
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    try:
        report = run_checks(code, df, key)
    except Exception as e:  # never die without a report
        report = {"ok": False, "errors": [f"checker crashed: {type(e).__name__}: {e}"], "warnings": [], "stats": {}}
    print(json.dumps(report, default=lambda o: None if isinstance(o, float) and math.isnan(o) else str(o)))


if __name__ == "__main__":
    main()
