"""Execution adapters: paper now, CCXT live later."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import ccxt

from trading.crypto.paper import Fill, PaperPortfolio


class Execution(Protocol):
    def execute(self, symbol: str, qty: float, mid_price: float) -> object: ...


@dataclass
class PaperExecution:
    portfolio: PaperPortfolio

    def execute(self, symbol: str, qty: float, mid_price: float) -> Fill:
        return self.portfolio.market_order(symbol, qty, mid_price)


@dataclass
class CcxtLiveExecution:
    """
    Live spot market orders via CCXT.

    Only use with trade-only API keys (NO withdraw). Prefer sandbox/testnet first.
    """

    exchange: ccxt.Exchange

    def execute(self, symbol: str, qty: float, mid_price: float) -> dict:
        if qty == 0:
            raise ValueError("qty must be non-zero")
        side = "buy" if qty > 0 else "sell"
        # mid_price unused for market orders; kept for interface parity with paper
        _ = mid_price
        return self.exchange.create_order(
            symbol=symbol,
            type="market",
            side=side,
            amount=abs(float(qty)),
        )
