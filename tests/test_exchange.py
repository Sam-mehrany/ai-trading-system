from trading.data.exchange import fetch_closed_ohlcv

H = 3_600_000  # 1h in ms


class FakeExchange:
    """Serves hourly candles 0..n-1 in pages, like a real exchange."""

    id = "fake"

    def __init__(self, n: int, page: int):
        self.candles = [[i * H, 1.0, 2.0, 0.5, 1.5, 10.0] for i in range(n)]
        self.page = page
        self.calls = 0

    def parse_timeframe(self, tf):
        return 3600

    def milliseconds(self):
        return len(self.candles) * H - 1  # last candle is still forming

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=None):
        self.calls += 1
        rows = [c for c in self.candles if c[0] >= since]
        return rows[: min(limit, self.page)]


def test_paginates_and_drops_forming_candle():
    ex = FakeExchange(n=25, page=10)
    out = fetch_closed_ohlcv(ex, "X/Y", "1h", since_ms=0, limit=10)
    assert [c[0] for c in out] == [i * H for i in range(24)]  # candle 24 still open
    assert ex.calls >= 3


def test_no_duplicates_when_since_is_mid_series():
    ex = FakeExchange(n=12, page=5)
    out = fetch_closed_ohlcv(ex, "X/Y", "1h", since_ms=5 * H, limit=5)
    ts = [c[0] for c in out]
    assert ts == sorted(set(ts))
    assert ts[0] == 5 * H and ts[-1] == 10 * H
