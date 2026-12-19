"""Crypto-specific settings (paper-first)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class CryptoConfig:
    exchange_id: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    ma_window: int = 20
    paper_cash: float = 10_000.0
    fee_bps: float = 7.0  # course commission assumption
    slippage_bps: float = 13.0  # course slippage assumption → 20 bps all-in
    position_notional: float = 1_000.0  # USDT to deploy when long
    max_position: float = 1.0  # base asset units (e.g. BTC)
    max_order_size: float = 1.0
    mode: str = "paper"  # paper | live
    state_path: str = "data/paper_portfolio.json"
    # Live keys — leave empty until you intentionally go live
    api_key: str = ""
    api_secret: str = ""

    @classmethod
    def from_env(cls) -> CryptoConfig:
        return cls(
            exchange_id=os.getenv("CRYPTO_EXCHANGE", "binance"),
            symbol=os.getenv("CRYPTO_SYMBOL", "BTC/USDT"),
            timeframe=os.getenv("CRYPTO_TIMEFRAME", "1h"),
            ma_window=int(os.getenv("MA_WINDOW", "20")),
            paper_cash=float(os.getenv("PAPER_CASH", "10000")),
            fee_bps=float(os.getenv("FEE_BPS", "10")),
            slippage_bps=float(os.getenv("SLIPPAGE_BPS", "5")),
            position_notional=float(os.getenv("POSITION_NOTIONAL", "1000")),
            max_position=float(os.getenv("CRYPTO_MAX_POSITION", "1")),
            max_order_size=float(os.getenv("CRYPTO_MAX_ORDER_SIZE", "1")),
            mode=os.getenv("CRYPTO_MODE", "paper").lower(),
            state_path=os.getenv("PAPER_STATE_PATH", "data/paper_portfolio.json"),
            api_key=os.getenv("EXCHANGE_API_KEY", ""),
            api_secret=os.getenv("EXCHANGE_API_SECRET", ""),
        )
