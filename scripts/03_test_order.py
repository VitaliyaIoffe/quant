#!/usr/bin/env python3
"""Stage 3: place a small paper limit order (safer than market for learning)."""

from __future__ import annotations

import argparse

from ib_async import IB

from trading.config import IBConfig, TradingConfig
from trading.data import get_quote
from trading.execution import place_limit_order, place_market_order, wait_for_fill


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper test order via IBKR TWS")
    parser.add_argument("--side", choices=["BUY", "SELL"], default="BUY")
    parser.add_argument("--qty", type=int, default=None)
    parser.add_argument("--symbol", default=None)
    parser.add_argument(
        "--market",
        action="store_true",
        help="Use market order instead of limit (still paper if port=7497)",
    )
    parser.add_argument(
        "--limit",
        type=float,
        default=None,
        help="Limit price. Default: last/close * 0.95 for BUY, * 1.05 for SELL",
    )
    args = parser.parse_args()

    ib_cfg = IBConfig.from_env()
    trade_cfg = TradingConfig.from_env()
    symbol = (args.symbol or trade_cfg.symbol).upper()
    qty = args.qty or trade_cfg.order_qty
    signed_qty = qty if args.side == "BUY" else -qty

    ib = IB()
    ib.connect(ib_cfg.host, ib_cfg.port, clientId=ib_cfg.client_id)

    if ib_cfg.port == 7496 or ib_cfg.port == 4001:
        raise SystemExit(
            f"Refusing to place orders on live port {ib_cfg.port}. "
            "Use paper: TWS 7497 or Gateway 4002."
        )

    print(f"Paper order: {args.side} {qty} {symbol}")

    if args.market:
        trade = place_market_order(ib, symbol, signed_qty)
    else:
        quote = get_quote(ib, symbol)
        ref = quote["last"] if quote["last"] == quote["last"] else quote["close"]
        # NaN check: float('nan') != float('nan')
        if ref != ref or ref is None:
            raise SystemExit("No usable last/close price for limit — try --market or set --limit")
        if args.limit is not None:
            limit_px = args.limit
        else:
            limit_px = round(float(ref) * (0.95 if args.side == "BUY" else 1.05), 2)
        print(f"Limit price: {limit_px}")
        trade = place_limit_order(ib, symbol, signed_qty, limit_px)

    trade = wait_for_fill(ib, trade, timeout=8.0)
    status = trade.orderStatus
    print("Order status:", status.status)
    print("Filled:", status.filled)
    print("Avg fill:", status.avgFillPrice)
    print("Order id:", trade.order.orderId)

    if status.status not in {"Filled", "Cancelled", "ApiCancelled"}:
        print("Still working — check TWS Order Management. Cancelling for safety...")
        ib.cancelOrder(trade.order)
        ib.sleep(1)
        print("Final status:", trade.orderStatus.status)

    ib.disconnect()


if __name__ == "__main__":
    main()
