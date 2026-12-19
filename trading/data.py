"""Broker-agnostic market data helpers."""

from __future__ import annotations

import pandas as pd
from ib_async import IB, Stock

# UI timeframe → (IB durationStr, barSizeSetting)
_TIMEFRAME_TO_IB: dict[str, tuple[str, str]] = {
    "5m": ("2 D", "5 mins"),
    "15m": ("5 D", "15 mins"),
    "1h": ("10 D", "1 hour"),
    "4h": ("30 D", "4 hours"),
    "1d": ("120 D", "1 day"),
}


def timeframe_to_ib(timeframe: str) -> tuple[str, str]:
    """Map dashboard timeframe to IB historical request settings."""
    try:
        return _TIMEFRAME_TO_IB[timeframe]
    except KeyError as exc:
        raise ValueError(f"Unsupported timeframe for IBKR: {timeframe}") from exc


def make_stock(symbol: str, exchange: str = "SMART", currency: str = "USD") -> Stock:
    return Stock(symbol, exchange, currency)


def get_historical_ohlcv(
    ib: IB,
    symbol: str,
    duration: str = "60 D",
    bar_size: str = "1 day",
) -> pd.DataFrame:
    """Fetch OHLCV bars (volume included for JIT / ensemble strategies)."""
    contract = make_stock(symbol)
    ib.qualifyContracts(contract)

    bars = ib.reqHistoricalData(
        contract,
        endDateTime="",
        durationStr=duration,
        barSizeSetting=bar_size,
        whatToShow="TRADES",
        useRTH=True,
        formatDate=1,
    )
    if not bars:
        raise RuntimeError(f"No historical data returned for {symbol}")

    frame = pd.DataFrame(
        {
            "date": [b.date for b in bars],
            "open": [b.open for b in bars],
            "high": [b.high for b in bars],
            "low": [b.low for b in bars],
            "close": [b.close for b in bars],
            "volume": [b.volume for b in bars],
        }
    )
    return frame.set_index("date").astype(float)


def get_historical_closes(
    ib: IB,
    symbol: str,
    duration: str = "60 D",
    bar_size: str = "1 day",
) -> pd.Series:
    """Fetch closes for moving-average / momentum strategies."""
    return get_historical_ohlcv(ib, symbol, duration=duration, bar_size=bar_size)[
        "close"
    ]


def get_quote(ib: IB, symbol: str, wait_sec: float = 2.0) -> dict:
    """Request a snapshot-style quote (may be delayed without live MD subscription)."""
    contract = make_stock(symbol)
    ib.qualifyContracts(contract)
    ticker = ib.reqMktData(contract, "", False, False)
    ib.sleep(wait_sec)
    quote = {
        "symbol": symbol,
        "bid": ticker.bid,
        "ask": ticker.ask,
        "last": ticker.last,
        "close": ticker.close,
    }
    ib.cancelMktData(contract)
    return quote
