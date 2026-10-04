import pandas as pd
import pytest

from trading.strategies.ports import UnsafeCode, check_ast, load_strategy_class
from trading.translate.check_worker import run_checks
from trading.translate.parity import compare
from trading.translate.prompt import EXAMPLE_PY, build_prompt
from trading.translate.translator import extract_code

GOOD = EXAMPLE_PY

LOOKAHEAD = EXAMPLE_PY.replace('entry = ta.crossover(fast, slow)',
                               'entry = df["close"].shift(-1) > df["close"]')

NEVER = EXAMPLE_PY.replace('entry = ta.crossover(fast, slow)', 'entry = df["close"] < 0')


@pytest.mark.parametrize("snippet", [
    "import os",
    "import subprocess",
    "from pathlib import Path",
    "x = open('f')",
    "x = eval('1')",
    "x = pd.read_csv('f')",
    "x = df.to_csv('f')",
    "x = np.lib",
    "x = ().__class__",
    "x = getattr(pd, 'read_csv')",
    "x = __import__('os')",
])
def test_unsafe_code_rejected(snippet):
    code = EXAMPLE_PY.replace("        p = self.params", f"        {snippet}\n        p = self.params")
    assert check_ast(code), snippet
    with pytest.raises(UnsafeCode):
        load_strategy_class(code, "x")


def test_good_code_loads_and_gets_key():
    cls = load_strategy_class(GOOD, "tv_abc")
    assert cls.key == "tv_abc" and cls.defaults["fast_len"] == 20
    assert len(cls.param_sets()) == 6


def test_checks_pass_good_code(ohlcv):
    rep = run_checks(GOOD, ohlcv, "tv_x")
    assert rep["ok"], rep["errors"]
    assert rep["stats"]["trades"] > 0


def test_checks_catch_lookahead(ohlcv):
    rep = run_checks(LOOKAHEAD, ohlcv, "tv_x")
    assert not rep["ok"] and any("LOOKAHEAD" in e for e in rep["errors"])


def test_checks_catch_dead_strategy(ohlcv):
    rep = run_checks(NEVER, ohlcv, "tv_x")
    assert not rep["ok"] and any("no entry signals" in e for e in rep["errors"])


def test_checks_catch_runtime_error(ohlcv):
    rep = run_checks(EXAMPLE_PY.replace('p["fast_len"]', 'p["missing"]', 1), ohlcv, "tv_x")
    assert not rep["ok"] and any("KeyError" in e for e in rep["errors"])


def test_extract_code_picks_python_block():
    text = "Here you go:\n```python\nclass A(Strategy):\n    pass\n```\nthanks"
    assert extract_code(text) == "class A(Strategy):\n    pass"


def test_prompt_contains_api_and_source():
    p = build_prompt("tv_k", "T", "//@version=5\nstrategy('T')")
    assert "ta.rsi(" in p and "ta.supertrend(" in p and 'key = "tv_k"' in p and "strategy('T')" in p


def test_parity_self_match(ohlcv):
    """A port compared with its own trade list must score 100 %."""
    cls = load_strategy_class(GOOD, "tv_x")
    from trading.backtest.costs import CostModel
    from trading.backtest.engine import Market, Signals, simulate

    m = Market.from_df(ohlcv)
    res = simulate(m, Signals.from_df(cls().signals(ohlcv)), CostModel(0, 0, 0, 0))
    tv = pd.DataFrame({
        "entry_ts": [m.index[t.entry_i] for t in res.trades], "entry_price": [t.entry_mid for t in res.trades],
        "exit_ts": [m.index[t.exit_i] for t in res.trades], "exit_price": [t.exit_mid for t in res.trades],
    })
    rep = compare(cls, dict(cls.defaults), ohlcv, tv)
    assert rep.entry_match == 1.0 and rep.exit_match == 1.0 and not rep.extra_port
    # drop one TV trade: still all TV trades matched, one extra port trade reported
    rep2 = compare(cls, dict(cls.defaults), ohlcv, tv.drop(index=1))
    assert rep2.entry_match == 1.0 and len(rep2.extra_port) == 1


def test_errors_quote_line_and_hint(ohlcv):
    bad = EXAMPLE_PY.replace('entry = ta.crossover(fast, slow)',
                             'entry = ta.crossover(fast, slow)\n        if entry:\n            pass')
    rep = run_checks(bad, ohlcv, "tv_x")
    msg = rep["errors"][0]
    assert "`if entry:`" in msg and "hint:" in msg and "np.where" in msg


@pytest.mark.parametrize("snippet", ["x = df['close'].bfill()", "x = df['close'].shift(-1)",
                                     "x = df['close'].shift(periods=-2)"])
def test_static_lookahead_rejected(snippet):
    code = EXAMPLE_PY.replace("        p = self.params", f"        {snippet}\n        p = self.params")
    assert any("LOOKAHEAD" in p for p in check_ast(code))


def test_harmless_converters_allowed():
    code = EXAMPLE_PY.replace("        p = self.params", "        t = pd.to_datetime(df.index)\n        p = self.params")
    assert check_ast(code) == []
