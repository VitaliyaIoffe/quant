#!/usr/bin/env python3
"""Stage 2: request market data for a stock."""

from __future__ import annotations

from ib_async import IB

from trading.config import IBConfig, TradingConfig
from trading.data import get_historical_closes, get_quote


def main() -> None:
    ib_cfg = IBConfig.from_env()
    trade_cfg = TradingConfig.from_env()
    ib = IB()
    ib.connect(ib_cfg.host, ib_cfg.port, clientId=ib_cfg.client_id)

    symbol = trade_cfg.symbol
    print(f"Quote for {symbol}:")
    quote = get_quote(ib, symbol)
    for k, v in quote.items():
        print(f"  {k}: {v}")

    print(f"\nLast {trade_cfg.ma_window}+ daily closes:")
    closes = get_historical_closes(ib, symbol)
    print(closes.tail(trade_cfg.ma_window + 2))

    ib.disconnect()


if __name__ == "__main__":
    main()
