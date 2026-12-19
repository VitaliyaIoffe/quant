"""Offline tests for unconstrained research backtests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading.research import (
    horizon_scan,
    momentum_signal,
    reversal_signal,
    unconstrained_backtest,
)


def _synthetic_closes(n: int = 400) -> pd.Series:
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0002, 0.01, size=n)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.Series(100 * np.cumprod(1 + rets), index=idx, name="close")


def test_momentum_and_reversal_signs():
    closes = pd.Series([100, 101, 103, 102, 104], dtype=float)
    mom = momentum_signal(closes, 1)
    rev = reversal_signal(closes, 1)
    assert mom.iloc[-1] == 1.0
    assert rev.iloc[-1] == -1.0


def test_unconstrained_backtest_metrics():
    closes = _synthetic_closes()
    signal = momentum_signal(closes, 12)
    bt, rep = unconstrained_backtest(closes, signal, cost_bps=20)
    assert len(bt) == len(closes)
    assert "equity" in bt.columns
    assert np.isfinite(rep.sharpe)
    assert rep.max_drawdown <= 0


def test_horizon_scan_ranks_strategies():
    closes = _synthetic_closes()
    volume = pd.Series(np.abs(np.random.default_rng(1).normal(1, 0.2, len(closes))), index=closes.index)
    scan = horizon_scan(closes, volume, lookbacks=[1, 6, 24], cost_bps=20)
    assert {"momentum", "reversal"} <= set(scan["kind"])
    assert "sharpe" in scan.columns
