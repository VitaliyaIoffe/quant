#!/usr/bin/env python3
"""Backtest MA strategy on recent public candles."""

from __future__ import annotations

from trading.crypto.backtest import run_ma_backtest
from trading.crypto.config import CryptoConfig
from trading.crypto.market import fetch_closes, make_exchange


def main() -> None:
    cfg = CryptoConfig.from_env()
    ex = make_exchange(cfg.exchange_id)
    closes = fetch_closes(ex, cfg.symbol, timeframe=cfg.timeframe, limit=500)
    result = run_ma_backtest(
        closes,
        starting_cash=cfg.paper_cash,
        notional=cfg.position_notional,
        ma_window=cfg.ma_window,
        fee_bps=cfg.fee_bps,
        slippage_bps=cfg.slippage_bps,
        symbol=cfg.symbol,
    )
    print(f"Bars: {len(closes)}")
    print(f"Fills: {result.fills}")
    print(f"Final equity: {result.final_equity:.2f}")
    print(f"Return: {result.total_return_pct:.2f}%")
    print(f"Realized PnL: {result.realized_pnl:.2f}")
    print(f"Fees: {result.fees_paid:.2f}")
    print("Equity tail:")
    print(result.equity_curve.tail(5))


if __name__ == "__main__":
    main()
