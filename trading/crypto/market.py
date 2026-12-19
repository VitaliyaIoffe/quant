"""Public (and optional private) market access via CCXT."""

from __future__ import annotations

from typing import Any

import ccxt
import pandas as pd


def make_exchange(
    exchange_id: str,
    *,
    api_key: str = "",
    api_secret: str = "",
    enable_rate_limit: bool = True,
) -> ccxt.Exchange:
    if not hasattr(ccxt, exchange_id):
        raise ValueError(f"Unknown exchange id: {exchange_id}")

    klass = getattr(ccxt, exchange_id)
    params: dict[str, Any] = {"enableRateLimit": enable_rate_limit}
    if api_key and api_secret:
        params["apiKey"] = api_key
        params["secret"] = api_secret
    return klass(params)


def fetch_ohlcv(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str = "1h",
    limit: int = 200,
) -> pd.DataFrame:
    raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    if not raw:
        raise RuntimeError(f"No OHLCV for {symbol} on {exchange.id}")

    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp")


def fetch_closes(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str = "1h",
    limit: int = 200,
) -> pd.Series:
    df = fetch_ohlcv(exchange, symbol, timeframe=timeframe, limit=limit)
    return df["close"].astype(float)


def fetch_ticker_price(exchange: ccxt.Exchange, symbol: str) -> float:
    ticker = exchange.fetch_ticker(symbol)
    last = ticker.get("last")
    if last is None:
        bid, ask = ticker.get("bid"), ticker.get("ask")
        if bid is not None and ask is not None:
            return float((bid + ask) / 2)
        raise RuntimeError(f"No usable price in ticker for {symbol}")
    return float(last)
