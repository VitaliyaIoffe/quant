#!/usr/bin/env python3
"""Fetch live public OHLCV via CCXT (no API keys)."""

from __future__ import annotations

from trading.crypto.config import CryptoConfig
from trading.crypto.market import fetch_ohlcv, fetch_ticker_price, make_exchange


def main() -> None:
    cfg = CryptoConfig.from_env()
    ex = make_exchange(cfg.exchange_id)
    price = fetch_ticker_price(ex, cfg.symbol)
    df = fetch_ohlcv(ex, cfg.symbol, timeframe=cfg.timeframe, limit=5)
    print(f"{cfg.exchange_id} {cfg.symbol} last≈{price}")
    print(df.tail())


if __name__ == "__main__":
    main()
