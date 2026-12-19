#!/usr/bin/env python3
"""
Stage 4–5: one paper trading cycle

  market data → MA20 strategy → risk manager → execution (only if delta ≠ 0)
"""

from __future__ import annotations

from ib_async import IB

from trading.config import IBConfig, TradingConfig
from trading.data import get_historical_closes
from trading.execution import place_market_order, wait_for_fill
from trading.portfolio import get_position_qty, summarize_positions
from trading.risk import RiskManager
from trading.strategy import desired_position, generate_signal


def main() -> None:
    ib_cfg = IBConfig.from_env()
    cfg = TradingConfig.from_env()

    if ib_cfg.port in {7496, 4001}:
        raise SystemExit(
            f"Refusing live port {ib_cfg.port}. Paper only: 7497 (TWS) or 4002 (Gateway)."
        )

    ib = IB()
    ib.connect(ib_cfg.host, ib_cfg.port, clientId=ib_cfg.client_id)

    symbol = cfg.symbol.upper()
    print("Accounts:", ib.managedAccounts())
    print("Positions before:", summarize_positions(ib))

    prices = get_historical_closes(ib, symbol)
    signal = generate_signal(prices, window=cfg.ma_window)
    target = desired_position(signal, cfg.order_qty)
    current = get_position_qty(ib, symbol)

    print(f"Last close: {float(prices.iloc[-1]):.2f}")
    print(f"Signal: {signal} → target position: {target}")
    print(f"Current {symbol} position: {current}")

    risk = RiskManager(
        max_position=cfg.max_position,
        max_order_size=cfg.max_order_size,
    )
    delta = risk.approve(symbol=symbol, current_qty=current, target_qty=target)
    for reason in risk.reasons:
        print("Risk:", reason)

    if delta is None:
        print("No order sent.")
        ib.disconnect()
        return

    trade = place_market_order(ib, symbol, delta)
    trade = wait_for_fill(ib, trade, timeout=15.0)
    status = trade.orderStatus
    print("Order status:", status.status)
    print("Filled:", status.filled, "@", status.avgFillPrice)
    print("Positions after:", summarize_positions(ib))

    ib.disconnect()


if __name__ == "__main__":
    main()
