"""Paper portfolio unit tests (no network)."""

from __future__ import annotations

import pytest

from trading.crypto.backtest import run_ma_backtest
from trading.crypto.paper import PaperPortfolio
from trading.strategy import target_qty_from_notional
import pandas as pd


def test_paper_buy_sell_roundtrip():
    book = PaperPortfolio(cash=10_000, fee_bps=10, slippage_bps=0)
    book.market_order("BTC/USDT", 0.1, 50_000)
    assert book.position("BTC/USDT") == pytest.approx(0.1)
    assert book.cash < 10_000
    book.market_order("BTC/USDT", -0.1, 51_000)
    assert book.position("BTC/USDT") == pytest.approx(0.0)
    assert book.realized_pnl != 0


def test_insufficient_cash():
    book = PaperPortfolio(cash=100, fee_bps=0, slippage_bps=0)
    with pytest.raises(ValueError, match="Insufficient cash"):
        book.market_order("BTC/USDT", 1.0, 50_000)


def test_target_qty_from_notional():
    assert target_qty_from_notional("BUY", 1000, 50_000) == pytest.approx(0.02)
    assert target_qty_from_notional("SELL", 1000, 50_000) == 0.0


def test_backtest_runs_offline():
    closes = pd.Series(
        [100 + i * 0.5 for i in range(80)],
        index=pd.date_range("2024-01-01", periods=80, freq="h", tz="UTC"),
    )
    result = run_ma_backtest(closes, starting_cash=10_000, notional=1_000, ma_window=20)
    assert result.fills >= 1
    assert result.final_equity > 0
