"""Tests for research strategies registered for paper trading."""

from __future__ import annotations

import pandas as pd
import pytest

from trading.crypto.backtest import run_strategy_backtest
from trading.strategies import available_strategies, momentum, reversal, run_strategy


def test_registry_includes_stat_arb_strategies():
    names = available_strategies()
    assert "momentum" in names
    assert "reversal" in names


def test_momentum_buys_after_up_move():
    closes = pd.Series([100 + i for i in range(60)], dtype=float)
    result = momentum(closes, float(closes.iloc[-1]), {"lookback": 48, "notional": 1000})
    assert result.signal == "BUY"
    assert result.target_qty > 0


def test_reversal_buys_after_down_move():
    closes = pd.Series([100 - i * 0.5 for i in range(10)], dtype=float)
    result = reversal(closes, float(closes.iloc[-1]), {"lookback": 1, "notional": 1000})
    assert result.signal == "BUY"


def test_generic_backtest_runs_for_momentum():
    closes = pd.Series(
        [100 + (i % 7) - 3 for i in range(120)],
        index=pd.date_range("2024-01-01", periods=120, freq="h", tz="UTC"),
        dtype=float,
    )
    result = run_strategy_backtest(
        closes,
        strategy_id="momentum",
        parameters={"lookback": 12, "notional": 1000},
        fee_bps=7,
        slippage_bps=13,
    )
    assert result.fills >= 1
    assert result.final_equity > 0


def test_run_strategy_unknown():
    with pytest.raises(ValueError, match="Unknown strategy"):
        run_strategy("nope", pd.Series([1.0, 2.0]), 2.0, {})
