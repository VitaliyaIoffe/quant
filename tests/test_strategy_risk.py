"""Unit tests that do not require TWS."""

from __future__ import annotations

import pandas as pd

from trading.risk import RiskManager
from trading.strategy import desired_position, generate_signal


def test_generate_signal_buy_above_ma():
    # Rising series → last price above MA20
    prices = pd.Series(range(1, 31), dtype=float)
    assert generate_signal(prices, window=20) == "BUY"


def test_generate_signal_sell_below_ma():
    prices = pd.Series(list(range(30, 0, -1)), dtype=float)
    assert generate_signal(prices, window=20) == "SELL"


def test_desired_position_long_only():
    assert desired_position("BUY", 5) == 5.0
    assert desired_position("SELL", 5) == 0.0


def test_risk_no_duplicate_buy():
    risk = RiskManager(max_position=10, max_order_size=5)
    assert risk.approve(symbol="AAPL", current_qty=1, target_qty=1) is None


def test_risk_approves_entry():
    risk = RiskManager(max_position=10, max_order_size=5)
    assert risk.approve(symbol="AAPL", current_qty=0, target_qty=1) == 1


def test_risk_kill_switch():
    risk = RiskManager()
    risk.arm_kill_switch("test")
    assert risk.approve(symbol="AAPL", current_qty=0, target_qty=1) is None
