"""Shared IBKR connection settings for paper trading."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class IBConfig:
    host: str = "127.0.0.1"
    port: int = 7497
    client_id: int = 1

    @classmethod
    def from_env(cls) -> IBConfig:
        return cls(
            host=os.getenv("IB_HOST", "127.0.0.1"),
            port=int(os.getenv("IB_PORT", "7497")),
            client_id=int(os.getenv("IB_CLIENT_ID", "1")),
        )


@dataclass(frozen=True)
class TradingConfig:
    symbol: str = "AAPL"
    order_qty: int = 1
    ma_window: int = 20
    max_position: int = 10
    max_order_size: int = 5

    @classmethod
    def from_env(cls) -> TradingConfig:
        return cls(
            symbol=os.getenv("SYMBOL", "AAPL"),
            order_qty=int(os.getenv("ORDER_QTY", "1")),
            ma_window=int(os.getenv("MA_WINDOW", "20")),
            max_position=int(os.getenv("MAX_POSITION", "10")),
            max_order_size=int(os.getenv("MAX_ORDER_SIZE", "5")),
        )
