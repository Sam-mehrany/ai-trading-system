"""Currency conversion for margin accounts.

A position's profit is earned in the pair's quote currency (EUR/USD: USD, USD/JPY: JPY)
and booked in the account currency. Pairs whose quote is the account currency need no
conversion; pairs whose base is the account currency convert at their own price. Other
crosses (EUR/GBP in a USD account) would need a third rate and are refused for now.
"""

from __future__ import annotations


def split(symbol: str) -> tuple[str, str]:
    base, _, quote = symbol.partition("/")
    if not base or not quote:
        raise ValueError(f"not a base/quote symbol: {symbol!r}")
    return base, quote


def supported(symbol: str, account: str) -> bool:
    return account in split(symbol)


def quote_to_account(symbol: str, price: float, account: str) -> float:
    """Account-currency value of one unit of the quote currency, at the pair's price."""
    base, quote = split(symbol)
    if quote == account:
        return 1.0
    if base == account:
        return 1.0 / price
    raise ValueError(f"{symbol}: neither side is the account currency {account}; crosses are not supported yet")
