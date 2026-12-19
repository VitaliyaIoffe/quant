"""Pure strategy logic — no broker imports."""

from __future__ import annotations

import pandas as pd


def generate_signal(prices: pd.Series, window: int = 20) -> str:
    """
    Simple MA crossover vs price:
      price > MA(window) → BUY (want long)
      otherwise         → SELL (want flat / exit)
    """
    if len(prices) < window:
        raise ValueError(f"Need at least {window} prices, got {len(prices)}")

    ma = prices.rolling(window).mean()
    last_price = float(prices.iloc[-1])
    last_ma = float(ma.iloc[-1])

    if pd.isna(last_ma):
        raise ValueError("Moving average is NaN — not enough data")

    return "BUY" if last_price > last_ma else "SELL"


def desired_position(signal: str, target_qty: float) -> float:
    """Map signal to a target position size (long-only)."""
    if signal == "BUY":
        return abs(float(target_qty))
    if signal == "SELL":
        return 0.0
    raise ValueError(f"Unknown signal: {signal}")


def target_qty_from_notional(signal: str, notional: float, price: float) -> float:
    """Convert USDT notional into base-asset qty when signal is BUY."""
    if price <= 0:
        raise ValueError("price must be positive")
    qty = float(notional) / float(price) if signal == "BUY" else 0.0
    return desired_position(signal, qty)
