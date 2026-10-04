"""Static analysis of Pine Script source.

Cheap, deterministic triage before any LLM work: what does the script declare,
what Pine features does it lean on, could it repaint, and how hard will a faithful
Python port be. The rules are deliberately simple regexes; they flag, they don't prove.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field

# Pine built-ins our indicator library implements with matching semantics
SUPPORTED_TA = {
    "sma", "ema", "rma", "wma", "hma", "vwma", "stdev", "highest", "lowest", "roc", "rsi", "tr", "atr",
    "bb", "kc", "macd", "dmi", "supertrend", "crossover", "crossunder", "cross", "change", "mom", "cum",
    "cci", "stoch", "mfi", "obv", "linreg", "percentrank", "pivothigh", "pivotlow", "barssince",
    "valuewhen", "sar", "vwap",
}


@dataclass
class PineAnalysis:
    version: int | None
    kind: str                                  # strategy / indicator / library / unknown
    declaration: dict = field(default_factory=dict)
    lines: int = 0
    inputs: int = 0
    ta_functions: list[str] = field(default_factory=list)
    unsupported_ta: list[str] = field(default_factory=list)
    features: dict = field(default_factory=dict)
    repaint_risk: str = "low"                  # low / medium / high
    repaint_reasons: list[str] = field(default_factory=list)
    translatability: str = "easy"              # easy / medium / hard / unsupported
    translatability_reasons: list[str] = field(default_factory=list)
    long_only_port_note: str | None = None
    license: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


_DISPLAY_LINE = re.compile(r"\b(table|label|line|box|polyline)\.|\bplot\w*\(|\bshow\w*|dash|alert|bgcolor", re.I)


def source_hash(source: str) -> str:
    """Hash of the code with comments and whitespace stripped: catches re-uploads."""
    code = re.sub(r"//.*", "", source)
    code = re.sub(r"\s+", "", code)
    return hashlib.sha1(code.encode()).hexdigest()


def _call_args(source: str, start: int) -> str:
    """Text inside the parentheses that open at or after `start` (handles nesting and strings)."""
    i = source.index("(", start)
    depth, j, in_str = 0, i, None
    while j < len(source):
        ch = source[j]
        if in_str:
            if ch == "\\":
                j += 1
            elif ch == in_str:
                in_str = None
        elif ch in "\"'":
            in_str = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return source[i + 1:j]
        j += 1
    return source[i + 1:]


def _kwargs(args: str) -> dict:
    out = {}
    for m in re.finditer(r"(\w+)\s*=\s*([^,=]+?)(?=,\s*\w+\s*=|$)", args.replace("\n", " ")):
        out[m.group(1)] = m.group(2).strip()
    return out


def _count(pattern: str, text: str, flags=re.M) -> int:
    return len(re.findall(pattern, text, flags))


def analyse(source: str) -> PineAnalysis:
    code = re.sub(r"//.*", "", source)          # ignore comments for feature detection
    v = re.search(r"//@version=(\d+)", source)
    decl = re.search(r"^\s*(strategy|indicator|study|library)\s*\(", code, re.M)
    kind = {"study": "indicator"}.get(decl.group(1), decl.group(1)) if decl else "unknown"
    declaration = _kwargs(_call_args(code, decl.start())) if decl else {}

    ta = sorted(set(re.findall(r"\bta\.(\w+)", code)))
    if (int(v.group(1)) if v else 0) < 4:
        # v1-v3 call built-ins without the ta. prefix
        ta = sorted(set(ta) | set(re.findall(r"\b(sma|ema|rsi|atr|crossover|crossunder|highest|lowest|stdev)\s*\(", code)))

    f = {
        "request_security": _count(r"\b(request\.)?security\s*\(", code),
        "security_lower_tf": _count(r"request\.security_lower_tf\s*\(", code),
        "lookahead_on": _count(r"lookahead\s*=\s*barmerge\.lookahead_on", code),
        "varip": _count(r"\bvarip\b", code),
        # realtime checks on display-only lines (tables, labels, dashboards) don't affect trades
        "barstate_realtime": sum(1 for ln in code.splitlines()
                                 if re.search(r"barstate\.(isrealtime|isnew)\b", ln)
                                 and not _DISPLAY_LINE.search(ln)),
        "barstate_confirmed": _count(r"barstate\.isconfirmed", code),
        "timenow": _count(r"\btimenow\b", code),
        "long_entries": _count(r"strategy\.(entry|order)\s*\([^)]*strategy\.long", code, re.S),
        "short_entries": _count(r"strategy\.(entry|order)\s*\([^)]*strategy\.short", code, re.S),
        "strategy_exit": _count(r"strategy\.exit\s*\(", code),
        "trailing": _count(r"trail_(points|offset|price)\s*=", code),
        "strategy_order": _count(r"strategy\.order\s*\(", code),
        "strategy_close": _count(r"strategy\.close(_all)?\s*\(", code),
        "arrays": _count(r"\barray\.", code),
        "matrix": _count(r"\bmatrix\.", code),
        "maps": _count(r"\bmap\.", code),
        "user_types": _count(r"^\s*type\s+\w+", code),
        "methods": _count(r"^\s*method\s+\w+", code),
        "imports": _count(r"^\s*import\s+\w+", code),
        "loops": _count(r"^\s*(for|while)\b", code),
        "var_state": _count(r"^\s*var\s", code),
        "time_filters": _count(r"\b(time|timestamp|session|dayofweek|hour)\s*[\(.]", code),
        "drawings": _count(r"\b(line|label|box|table|polyline)\.new\s*\(", code),
        # option strikes / premiums: the script models derivatives, not the spot price it runs on
        "options_logic": _count(r"(?i)\b(strike|premium|expiry|strangle|straddle)\w*", code)
                         + _count(r"\b\w+(CE|PE)\b", code),
    }
    a = PineAnalysis(
        version=int(v.group(1)) if v else None, kind=kind, declaration=declaration,
        lines=len([ln for ln in source.splitlines() if ln.strip()]),
        inputs=_count(r"\binput(\.\w+)?\s*\(", code),
        ta_functions=ta, unsupported_ta=[t for t in ta if t not in SUPPORTED_TA], features=f,
    )

    lic = re.search(r"Mozilla Public License\s*([\d.]+)?|CC BY-NC-SA\s*[\d.]*|MIT License", source, re.I)
    a.license = lic.group(0).strip() if lic else None

    # ---- repaint risk
    reasons = []
    if f["lookahead_on"]:
        reasons.append("request.security with lookahead_on (future data on historical bars)")
    if f["varip"] or f["barstate_realtime"] or f["timenow"]:
        reasons.append("realtime-only state (varip / barstate.isrealtime / timenow)")
    if declaration.get("calc_on_every_tick", "").lower() == "true":
        reasons.append("calc_on_every_tick=true: backtest and live fills differ")
    if reasons:
        a.repaint_risk = "high"
    elif f["request_security"]:
        a.repaint_risk = "medium"
        reasons.append("request.security: safe only if it uses confirmed higher-timeframe bars")
    a.repaint_reasons = reasons

    # ---- translatability
    why = []
    if kind != "strategy":
        a.translatability, why = "unsupported", [f"script is a {kind}, not a strategy"]
    elif f["security_lower_tf"] or f["varip"]:
        a.translatability, why = "unsupported", ["needs intrabar data (lower-timeframe or varip)"]
    elif f["options_logic"] >= 5:
        a.translatability, why = "unsupported", ["models options (strikes / premiums), not spot trading"]
    else:
        hard = [k for k in ("arrays", "matrix", "maps", "user_types", "methods", "imports", "request_security")
                if f[k]]
        if hard:
            why.append("uses " + ", ".join(hard))
        if int(declaration.get("pyramiding", "0") or 0) > 1:
            why.append("pyramiding > 1 (engine holds one position)")
        if f["strategy_order"]:
            why.append("strategy.order sizing")
        if a.unsupported_ta:
            why.append("indicators without a library equivalent: " + ", ".join(a.unsupported_ta))
        if a.lines > 400:
            why.append(f"{a.lines} lines")
        if why:
            a.translatability = "hard"
        else:
            medium = []
            if f["loops"]:
                medium.append("loops")
            if f["var_state"]:
                medium.append("var state")
            if f["trailing"]:
                medium.append("trailing exits")
            if f["time_filters"]:
                medium.append("time/session filters")
            if a.lines > 150:
                medium.append(f"{a.lines} lines")
            a.translatability = "medium" if medium else "easy"
            why = medium
    a.translatability_reasons = why

    if f["short_entries"]:
        a.long_only_port_note = ("has short entries: the spot port trades the long side only, "
                                 "a short entry is treated as an exit of the long")
    return a
