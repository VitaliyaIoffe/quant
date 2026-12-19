"""IBKR order execution layer."""

from __future__ import annotations

from ib_async import IB, LimitOrder, MarketOrder, Trade

from trading.data import make_stock


def place_market_order(ib: IB, symbol: str, qty: int) -> Trade:
    """qty > 0 → BUY, qty < 0 → SELL."""
    if qty == 0:
        raise ValueError("qty must be non-zero")

    action = "BUY" if qty > 0 else "SELL"
    contract = make_stock(symbol)
    ib.qualifyContracts(contract)
    order = MarketOrder(action, abs(qty))
    return ib.placeOrder(contract, order)


def place_limit_order(ib: IB, symbol: str, qty: int, limit_price: float) -> Trade:
    if qty == 0:
        raise ValueError("qty must be non-zero")

    action = "BUY" if qty > 0 else "SELL"
    contract = make_stock(symbol)
    ib.qualifyContracts(contract)
    order = LimitOrder(action, abs(qty), limit_price)
    return ib.placeOrder(contract, order)


def wait_for_fill(ib: IB, trade: Trade, timeout: float = 10.0) -> Trade:
    """Poll until filled/cancelled or timeout."""
    elapsed = 0.0
    step = 0.5
    while elapsed < timeout:
        ib.sleep(step)
        elapsed += step
        status = trade.orderStatus.status
        if status in {"Filled", "Cancelled", "ApiCancelled", "Inactive"}:
            break
    return trade


def execute(ib: IB, symbol: str, signal: str, quantity: int) -> Trade | None:
    """Legacy helper used by early tutorials — prefer risk-aware main loop."""
    if signal == "BUY":
        return place_market_order(ib, symbol, abs(quantity))
    if signal == "SELL":
        return place_market_order(ib, symbol, -abs(quantity))
    return None
