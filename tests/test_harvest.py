from trading.harvest import pine
from trading.harvest.tradingview import normalise_url, parse_script_page

SIMPLE = '''// This source code is subject to the terms of the Mozilla Public License 2.0
//@version=5
strategy("RSI dip", overlay=true, initial_capital=1000, commission_value=0.1, pyramiding=0)
len = input.int(14, "RSI length")
r = ta.rsi(close, len)
if ta.crossover(r, 30)
    strategy.entry("L", strategy.long)
if ta.crossunder(r, 70)
    strategy.close("L")
'''

HARD = '''//@version=5
strategy("HTF thing", pyramiding=3)
htf = request.security(syminfo.tickerid, "D", close, lookahead=barmerge.lookahead_on)
var float[] buf = array.new_float()
array.push(buf, close)
if close > htf
    strategy.entry("L", strategy.long)
if close < htf
    strategy.entry("S", strategy.short)
'''


def test_simple_strategy_is_easy():
    a = pine.analyse(SIMPLE)
    assert a.version == 5 and a.kind == "strategy"
    assert a.declaration["initial_capital"] == "1000"
    assert a.ta_functions == ["crossover", "crossunder", "rsi"] and not a.unsupported_ta
    assert a.translatability == "easy" and a.repaint_risk == "low"
    assert a.license.startswith("Mozilla Public License")
    assert a.features["long_entries"] == 1 and a.features["strategy_close"] == 1


def test_hard_strategy_flags():
    a = pine.analyse(HARD)
    assert a.repaint_risk == "high"
    assert a.translatability == "hard"
    assert any("arrays" in r for r in a.translatability_reasons)
    assert any("pyramiding" in r for r in a.translatability_reasons)
    assert a.long_only_port_note


def test_indicator_is_unsupported():
    a = pine.analyse('//@version=5\nindicator("x")\nplot(close)\n')
    assert a.kind == "indicator" and a.translatability == "unsupported"


def test_source_hash_ignores_comments_and_whitespace():
    assert pine.source_hash(SIMPLE) == pine.source_hash("// other comment\n" + SIMPLE.replace("    ", "\t"))


def test_parse_script_page():
    html = ('<html><title>X</title><script>'
            '"script":{"id":1,"content":"","access":1,"script_id_part":"PUB;abc","version_maj":3,'
            '"script_type":"strategy","lib_id":""},'
            '"page_title":"Cool Strat by someone","created_at":"2026-01-02T03:04:05+00:00",'
            '"likes_count":42,"views":1000,"description":"Line one\\nLine \\"two\\""'
            '</script></html>')
    url = "https://www.tradingview.com/script/AbC123-Cool-Strat/"
    p = parse_script_page(url, html)
    assert (p.title, p.author, p.access, p.version, p.script_id_part) == ("Cool Strat", "someone", "open_source", 3, "PUB;abc")
    assert p.description == 'Line one\nLine "two"' and p.likes == 42 and p.slug_id == "AbC123"


def test_normalise_url():
    assert normalise_url("/script/AbC123-Cool-Strat/?x=1") == "https://www.tradingview.com/script/AbC123-Cool-Strat/"


def test_display_only_realtime_checks_are_not_repaint():
    src = SIMPLE + 'if showDash and (barstate.islastconfirmedhistory or barstate.isrealtime)\n    table.cell(t, 0, 0, "x")\n'
    assert pine.analyse(src).repaint_risk == "low"
    src2 = SIMPLE + "go = barstate.isrealtime and close > open\n"
    assert pine.analyse(src2).repaint_risk == "high"


def test_options_strategies_are_unsupported():
    src = SIMPLE + "\n".join(f"strike{s} = close + {i}\npremium{s} = 100.0" for i, s in enumerate(["CE", "PE", "CE2"]))
    a = pine.analyse(src)
    assert a.translatability == "unsupported" and "options" in a.translatability_reasons[0]
